"""llmobs: log LLM calls to SQLite, rerun labelled cases, view a local dashboard. Stdlib only."""
import argparse
import contextlib
import contextvars
import importlib
import json
import os
import sqlite3
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
_case = contextvars.ContextVar("case", default=None)  # (run_id, case_id, [costs])

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, ts REAL, run_id INTEGER, case_id TEXT,
  model TEXT, prompt_version TEXT, messages TEXT, output TEXT, retrieval TEXT, latency_ms REAL,
  input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, error TEXT);
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, ts REAL, suite TEXT, model TEXT,
  prompt_version TEXT, baseline_id INTEGER, regressions INTEGER);
CREATE TABLE IF NOT EXISTS results(run_id INTEGER, case_id TEXT, passed INTEGER, reasons TEXT,
  recall REAL, latency_ms REAL, cost_usd REAL, output TEXT, PRIMARY KEY(run_id, case_id));
"""


@contextlib.contextmanager
def db():
    con = sqlite3.connect(os.environ.get("LLMOBS_DB", "llmobs.db"), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        with con:
            yield con
    finally:
        con.close()


def insert(con, table, **row):
    sql = f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})"
    return con.execute(sql, list(row.values())).lastrowid


def cost_of(model, input_tokens, output_tokens):
    """USD from prices.json (per 1M tokens). None means unknown, which is not the same as free."""
    path = Path(os.environ.get("LLMOBS_PRICES", HERE / "prices.json"))
    price = json.loads(path.read_text()).get(model) if path.exists() else None
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


def log_call(model, messages, output, latency_ms, input_tokens=None, output_tokens=None,
             retrieval=None, prompt_version=None, error=None):
    """Record one call. Use directly if you call your LLM some other way than llm()."""
    run_id, case_id, costs = _case.get() or (None, None, None)
    cost = cost_of(model, input_tokens, output_tokens)
    if costs is not None:
        costs.append(cost)
    with db() as con:
        insert(con, "calls", ts=time.time(), run_id=run_id, case_id=case_id, model=model,
               prompt_version=prompt_version, messages=json.dumps(messages), output=output,
               retrieval=json.dumps(retrieval or []), latency_ms=latency_ms,
               input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost, error=error)


def llm(messages, model, retrieval=None, prompt_version=None):
    """Call any OpenAI-compatible chat API and log it. retrieval: [{"id", "score", "text"}].

    LLMOBS_BASE_URL defaults to local Ollama; set LLMOBS_API_KEY for Groq, Gemini, etc.
    model="mock" runs offline and echoes the prompt.
    """
    start = time.perf_counter()
    output, usage, error = None, {}, None
    try:
        if model == "mock":
            output = "\n".join(m["content"] for m in messages)
            usage = {"prompt_tokens": len(output) // 4, "completion_tokens": len(output) // 4}
        else:
            base = os.environ.get("LLMOBS_BASE_URL", "http://localhost:11434/v1").rstrip("/")
            headers = {"Content-Type": "application/json", "User-Agent": "llmobs"}
            if key := os.environ.get("LLMOBS_API_KEY"):
                headers["Authorization"] = f"Bearer {key}"
            body = json.dumps({"model": model, "messages": messages, "temperature": 0}).encode()
            req = urllib.request.Request(f"{base}/chat/completions", body, headers)
            with urllib.request.urlopen(req, timeout=120) as res:
                data = json.load(res)
            output = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
        return output
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        log_call(model, messages, output, (time.perf_counter() - start) * 1000,
                 usage.get("prompt_tokens"), usage.get("completion_tokens"),
                 retrieval, prompt_version, error)


def load_cases(path):
    cases = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ValueError("cases file is empty or has duplicate ids")
    for c in cases:
        if not (c.get("expect") or c.get("forbid") or c.get("docs")):
            raise ValueError(f"case {c['id']} has no expect, forbid or docs, so it could never fail")
    return cases


def check(case, output, retrieved):
    """Return (failure reasons, retrieval recall or None)."""
    text = (output or "").lower()
    reasons = [f"missing '{s}'" for s in case.get("expect", []) if s.lower() not in text]
    reasons += [f"contains '{s}'" for s in case.get("forbid", []) if s.lower() in text]
    want = set(case.get("docs", []))
    reasons += [f"doc '{d}' not retrieved" for d in sorted(want - retrieved)]
    return reasons, (len(want & retrieved) / len(want) if want else None)


def run(target, cases_path, model, prompt_path, baseline=None):
    """Run every case through target(question, model, prompt, prompt_version). Returns (run_id, regressed ids)."""
    module, _, func = target.partition(":")
    sys.path.insert(0, os.getcwd())
    answer = getattr(importlib.import_module(module), func)
    cases = load_cases(cases_path)
    prompt = Path(prompt_path).read_text(encoding="utf-8")
    version, suite = Path(prompt_path).stem, Path(cases_path).resolve().as_posix()

    with db() as con:
        if baseline is None:
            # Last run without regressions, so a broken run never becomes the new normal.
            row = con.execute("SELECT id FROM runs WHERE suite=? AND regressions=0 ORDER BY id DESC",
                              (suite,)).fetchone()
            baseline = row and row["id"]
        passed_before = {r["case_id"] for r in con.execute(
            "SELECT case_id FROM results WHERE run_id=? AND passed=1", (baseline,))}
        # regressions stays NULL until the run finishes, so a crashed run is never a baseline.
        run_id = insert(con, "runs", ts=time.time(), suite=suite, model=model,
                        prompt_version=version, baseline_id=baseline)

    regressed = []
    for case in cases:
        costs, output, error = [], None, None
        token = _case.set((run_id, case["id"], costs))
        start = time.perf_counter()
        try:
            output = answer(case["input"], model, prompt, version)
        except Exception as e:
            error = f"error: {type(e).__name__}: {e}"
        finally:
            latency = (time.perf_counter() - start) * 1000
            _case.reset(token)
        with db() as con:
            retrieved = {d["id"] for r in con.execute(
                "SELECT retrieval FROM calls WHERE run_id=? AND case_id=?", (run_id, case["id"]))
                for d in json.loads(r["retrieval"])}
            reasons, recall = check(case, output, retrieved)
            if error:
                reasons = [error]
            cost = sum(costs) if costs and None not in costs else None
            insert(con, "results", run_id=run_id, case_id=case["id"], passed=not reasons,
                   reasons="; ".join(reasons), recall=recall, latency_ms=latency,
                   cost_usd=cost, output=output)
        if reasons and case["id"] in passed_before:
            regressed.append(case["id"])
        print(f"{'FAIL' if reasons else 'pass'}  {case['id']}  {'; '.join(reasons)}")

    with db() as con:
        con.execute("UPDATE runs SET regressions=? WHERE id=?", (len(regressed), run_id))
    return run_id, regressed


def percentile(values, p):
    """Nearest-rank percentile."""
    values = sorted(values)
    return values[max(0, -(-len(values) * p // 100) - 1)] if values else None


def api(path, query):
    with db() as con:
        rows = lambda sql, *args: [dict(r) for r in con.execute(sql, args)]
        if path == "/api/calls":
            every = rows("SELECT latency_ms, cost_usd, error FROM calls")
            latencies = [r["latency_ms"] for r in every]
            stats = {"calls": len(every), "errors": sum(bool(r["error"]) for r in every),
                     "p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
                     "cost": sum(r["cost_usd"] or 0 for r in every),
                     "unpriced": sum(r["cost_usd"] is None for r in every)}
            return {"stats": stats, "calls": rows("SELECT * FROM calls ORDER BY id DESC LIMIT 200")}
        if path == "/api/runs":
            return rows("""SELECT runs.*, COUNT(case_id) total, SUM(passed) passed, AVG(recall) recall,
                AVG(latency_ms) latency_ms, SUM(cost_usd) cost_usd, COUNT(cost_usd) priced
                FROM runs LEFT JOIN results ON run_id=runs.id GROUP BY runs.id ORDER BY runs.id DESC""")
        if path == "/api/run":
            return rows("""SELECT r.*, b.passed baseline_passed FROM results r
                JOIN runs ON runs.id=r.run_id
                LEFT JOIN results b ON b.run_id=runs.baseline_id AND b.case_id=r.case_id
                WHERE r.run_id=? ORDER BY r.case_id""", query.get("id", [0])[0])
    return None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        port = self.server.server_address[1]
        # Blocks DNS rebinding: logs can hold private prompts.
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403)
        if url.path == "/":
            body, kind = (HERE / "ui.html").read_bytes(), "text/html; charset=utf-8"
        else:
            data = api(url.path, parse_qs(url.query))
            if data is None:
                return self.send_error(404)
            body, kind = json.dumps(data).encode(), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llmobs")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run labelled cases; exit 1 on regressions")
    r.add_argument("target", help="module:function")
    r.add_argument("--cases", required=True)
    r.add_argument("--prompt", required=True)
    r.add_argument("--model", default="mock")
    r.add_argument("--baseline", type=int, help="run id to compare with (default: last clean run)")
    s = sub.add_parser("serve", help="open the dashboard")
    s.add_argument("--port", type=int, default=8321)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        print(f"http://127.0.0.1:{args.port}")
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    run_id, regressed = run(args.target, args.cases, args.model, args.prompt, args.baseline)
    with db() as con:
        failed = con.execute("SELECT COUNT(*) FROM results WHERE run_id=? AND passed=0", (run_id,)).fetchone()[0]
        has_baseline = con.execute("SELECT baseline_id FROM runs WHERE id=?", (run_id,)).fetchone()[0]
    print(f"run {run_id}: {failed} failed, {len(regressed)} regressed" + (f": {', '.join(regressed)}" if regressed else ""))
    return 1 if regressed or (failed and not has_baseline) else 0


if __name__ == "__main__":
    import llmobs  # run as the importable module, so the target app shares its case context
    sys.exit(llmobs.main())
