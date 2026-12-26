"""Run RCIA's labelled pairs through llmobs. RCIA itself is not modified.

--model heuristic uses RCIA's built-in rules (free, offline). Any other model replaces RCIA's
Anthropic call with llmobs.llm, and --prompt replaces its classification prompt.
`python rcia_eval/adapter.py` regenerates cases.jsonl from RCIA's EVAL_LABELS.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), os.environ.get("RCIA_PATH", str(ROOT / "RCIA"))]

import llmobs  # noqa: E402
from backend.app import agent  # noqa: E402
from backend.app.corpus_data import EVAL_LABELS, INTERNAL_POLICIES  # noqa: E402
from backend.app.retrieval import HybridRetriever  # noqa: E402

CORPUS = [{"id": f"{doc}::{section}", "doc_title": doc, "section": section, "text": text}
          for doc, clauses in INTERNAL_POLICIES.items() for section, text in clauses]
RETRIEVER = HybridRetriever(CORPUS)
LABELS = ("contradicts", "tightens", "loosens", "no-op")


def answer(case, model, prompt, prompt_version):
    """Mirrors RCIA's /api/eval for one (regulation clause, internal clause) pair."""
    start = time.perf_counter()
    found = RETRIEVER.retrieve(case["clause"], top_k=5)
    docs = [{"id": c.clause_id, "score": round(c.rerank_score, 3), "text": c.text} for c in found]
    pending = [docs]  # attach retrieval to the first logged call only

    def call(system, user, max_tokens=400):
        classifying = system.startswith("You are a compliance analyst")
        system = prompt.strip() if classifying else system
        out = llmobs.llm([{"role": "system", "content": system}, {"role": "user", "content": user}],
                         model, retrieval=pending.pop() if pending else None, prompt_version=prompt_version)
        # RCIA silently falls back to its rules on a bad reply, which would hide the model's failure.
        if classifying and ("|" not in out or out.split("|")[0].strip().lower() not in LABELS):
            raise ValueError(f"unparseable classification: {out[:80]!r}")
        return out

    agent._USE_LLM, agent._llm_call = model != "heuristic", call
    target = next((c for c in found if c.clause_id == case["target"]), None)
    label = "no-op"
    if target and not target.below_threshold:
        row = next(c for c in CORPUS if c["id"] == target.clause_id)
        label = agent.run_agent_pipeline(
            case["clause"], row, target.rerank_score, CORPUS, regulation_id="eval",
            regulation_clause_id="eval", internal_policy_id=row["doc_title"],
            internal_clause_id=row["id"]).impact_type
    if pending:  # no LLM call was made, so log the step itself
        llmobs.log_call(model if model == "heuristic" else "gated", [{"role": "user", "content": case["clause"]}],
                        label, (time.perf_counter() - start) * 1000, 0, 0, docs, prompt_version)
    return label


if __name__ == "__main__":
    lines = []
    for n, label in enumerate(EVAL_LABELS, 1):
        target = f"{label['internal_doc']}::{label['internal_section']}"
        case = {"id": f"{n:02d}-{label['internal_doc'].split()[0].lower()}-{label['internal_section']}",
                "input": {"clause": label["regulation_clause_text"], "target": target},
                "expect": [label["true_impact_type"]]}
        if label["is_impacted"]:
            case["docs"] = [target]
        lines.append(json.dumps(case))
    Path(__file__).with_name("cases.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} cases")
