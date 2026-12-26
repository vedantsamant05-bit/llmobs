"""python test_llmobs.py"""
import os
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

os.chdir(Path(__file__).parent)

with tempfile.TemporaryDirectory() as tmp:
    os.environ["LLMOBS_DB"] = str(Path(tmp) / "t.db")
    import llmobs

    def go(prompt):
        return llmobs.main(["run", "example.app:answer", "--cases", "example/cases.jsonl",
                            "--prompt", f"example/{prompt}.txt"])

    assert go("v1") == 0
    assert go("v2") == 1
    assert go("v2") == 1, "a broken run must not become the baseline"
    assert go("v1") == 0

    data = llmobs.api("/api/calls", {})
    assert data["stats"]["calls"] == 16 and data["stats"]["cost"] > 0
    assert [r["regressions"] for r in llmobs.api("/api/runs", {})] == [0, 4, 4, 0]
    assert llmobs.cost_of("unknown-model", 10, 10) is None
    assert llmobs.percentile([1, 2, 3, 4], 50) == 2 and llmobs.percentile([], 95) is None

    server = llmobs.ThreadingHTTPServer(("127.0.0.1", 0), llmobs.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    assert urllib.request.urlopen(url + "/api/runs").status == 200
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers={"Host": "evil.example"}))
        raise AssertionError("foreign Host header accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    server.shutdown()
    server.server_close()

print("ok")
