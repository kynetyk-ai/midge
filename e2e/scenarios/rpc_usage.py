#!/usr/bin/env python3
"""`assistant_message_end` carries the provider's token counts.

    python3 e2e/scenarios/rpc_usage.py [--image midge-test] [--name midge-e2e]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl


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
        frames = midgectl.prompt("Reply with the single word: ready.")
        ends = [f for f in frames if isinstance(f, dict) and f.get("type") == "assistant_message_end"]
        usage = ends[-1].get("usage") if ends else None
        results.append(("assistant_message_end arrives", bool(ends), json.dumps(ends)[:200]))
        results.append((
            "it carries usage {input, output, cached}",
            isinstance(usage, dict) and sorted(usage) == ["cached", "input", "output"],
            json.dumps(usage),
        ))
        results.append((
            "the counts are positive integers",
            isinstance(usage, dict) and usage["input"] > 0 and usage["output"] > 0,
            json.dumps(usage),
        ))
        log = midgectl._docker("exec", midgectl.CONTAINER, "cat", f"{midgectl.RUN}/midge.log")
        line = next((ln for ln in log.splitlines() if "provider_usage" in ln), "")
        results.append((
            "the frame matches the provider_usage log line",
            isinstance(usage, dict)
            and f"input={usage['input']} output={usage['output']} cached={usage['cached']}" in line,
            line[-90:] or "no provider_usage line",
        ))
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
