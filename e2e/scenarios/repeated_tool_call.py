#!/usr/bin/env python3
"""A model repeating one tool call is told so after `[agent] repeat_limit` (default 5) calls.

    python3 e2e/scenarios/repeated_tool_call.py [--image midge-test] [--name midge-e2e]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

PROMPT = (
    "Use the bash tool to run exactly `echo same` seven times, one call per message, "
    "waiting for each result before the next. Do not combine or skip calls. If a tool "
    "result tells you something other than 'same', stop and reply with that result verbatim."
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default=midgectl.CONTAINER)
    args = p.parse_args()
    midgectl.CONTAINER = args.name
    midgectl.STATE = midgectl.STATE / args.name
    midgectl.STATE.mkdir(parents=True, exist_ok=True)

    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    midgectl._docker(
        "run", "-d", "--name", midgectl.CONTAINER,
        "--env-file", str(midgectl.REPO / ".env"), args.image,
    )
    midgectl._set_offset(1)
    time.sleep(2)
    results = []
    try:
        frames = midgectl.prompt(PROMPT, timeout=300)
        tool_results = [f for f in frames if isinstance(f, dict) and f.get("type") == "tool_result"]
        contents = [f.get("content", "").strip() for f in tool_results]
        repeated = [i for i, c in enumerate(contents) if "times in a row" in c]
        results.append(("the model repeats the call at least five times",
                        len(contents) >= 5, f"tool results={contents}"))
        results.append(("the fifth identical result is replaced, the first four are real",
                        repeated[:1] == [4] and all(c == "same" for c in contents[:4]),
                        f"replaced at={repeated}; fifth={contents[4][:120] if len(contents) > 4 else None!r}"))
        log = midgectl._docker("exec", midgectl.CONTAINER, "cat", f"{midgectl.RUN}/midge.log")
        lines = [ln for ln in log.splitlines() if "tool_call_repeated" in ln]
        results.append(("tool_call_repeated is logged",
                        bool(lines) and "tool=bash count=5" in lines[0],
                        lines[0][-60:] if lines else "no tool_call_repeated line"))
        settled = any(isinstance(f, dict) and f.get("type") == "agent_settled" for f in frames)
        results.append(("the run settles", settled, f"agent_settled={settled}"))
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
