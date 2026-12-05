#!/usr/bin/env python3
"""An extension tool asks the host and gets the answer back in the same turn.

    python3 e2e/scenarios/host_requests.py [--image midge-test]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

EXT = """from midge.host import HostUnavailable, request
from midge.tools import tool


@tool
async def ask_host(question: str) -> str:
    \"\"\"Ask the host a question and return its answer.\"\"\"
    try:
        return str(await request("e2e.ask", {"question": question}, timeout=60))
    except HostUnavailable as e:
        return f"HostUnavailable: {e}"
"""

PROMPT = (
    "Call the ask_host tool with the question 'what is the codeword?' "
    "and reply with exactly what it returns."
)


def _of(frames: list, kind: str) -> list[dict]:
    return [f for f in frames if isinstance(f, dict) and f.get("type") == kind]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    image = p.parse_args().image
    ext_dir = midgectl.STATE / "host_requests"
    shutil.rmtree(ext_dir, ignore_errors=True)
    ext_dir.mkdir(parents=True)
    (ext_dir / "ask_ext.py").write_text(EXT)

    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    midgectl._docker(
        "run", "-d", "--name", midgectl.CONTAINER, "--env-file", str(midgectl.REPO / ".env"),
        "-v", f"{ext_dir}:/opt/ext:ro", image, "--extension-dir", "/opt/ext",
    )
    midgectl._set_offset(1)
    time.sleep(2)
    results = []
    try:
        declared = midgectl.call("set_host_requests", {"kinds": ["e2e.ask"]})
        results.append(("host declares the kind", bool(declared and declared.get("success")),
                        json.dumps(declared)))

        midgectl.send_raw(json.dumps({"id": "p1", "type": "prompt", "message": PROMPT}))
        frames = midgectl.read_new(timeout=120, until='"host_request"')
        requests = _of(frames, "host_request")
        calls = _of(frames, "tool_call_end")
        req = requests[0] if requests else {}
        results.append(("the tool's question reaches the host",
                        req.get("kind") == "e2e.ask" and "codeword" in json.dumps(req.get("payload")),
                        json.dumps(req)[:200] or "no host_request frame"))
        results.append(("the request names the waiting tool call",
                        bool(calls) and req.get("tool_call_id") == calls[-1].get("id"),
                        f"tool_call_id={req.get('tool_call_id')} call ids={[c.get('id') for c in calls]}"))

        if req:
            midgectl.send_raw(json.dumps({"id": "a1", "type": "host_response",
                                          "request_id": req["request_id"], "payload": "OSPREY"}))
        frames += midgectl.read_new(timeout=120, until="agent_settled")
        answered = next((f for f in frames if isinstance(f, dict) and f.get("id") == "a1"), None)
        results.append(("the answer is accepted mid-turn",
                        bool(answered and answered.get("success")), json.dumps(answered)))
        tool_results = [f.get("content", "") for f in _of(frames, "tool_result")]
        text = "".join(f.get("delta", "") for f in _of(frames, "assistant_text_delta"))
        results.append(("the tool returns the host's answer",
                        any("OSPREY" in c for c in tool_results), f"tool results={tool_results}"))
        results.append(("the model reports the answer", "OSPREY" in text, f"text={text[:120]!r}"))

        off = midgectl.call("set_host_requests", {"kinds": []})
        midgectl.send_raw(json.dumps({"id": "p2", "type": "prompt", "message": PROMPT}))
        frames = midgectl.read_new(timeout=120, until="agent_settled")
        tool_results = [f.get("content", "") for f in _of(frames, "tool_result")]
        results.append(("with the channel off, the tool is told at once and nothing is sent",
                        bool(off and off.get("success"))
                        and not _of(frames, "host_request")
                        and any("HostUnavailable" in c for c in tool_results),
                        f"host_request frames={len(_of(frames, 'host_request'))} "
                        f"tool results={tool_results}"))
    except Exception as e:
        results.append(("scenario", False, f"{type(e).__name__}: {e}"))
    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    for name, ok, ev in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {ev}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([(r[0], "PASS" if r[1] else "FAIL") for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
