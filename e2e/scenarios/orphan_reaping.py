#!/usr/bin/env python3
"""A process the `bash` tool backgrounds and abandons is reaped, not left a zombie (#184).

    python3 e2e/scenarios/orphan_reaping.py

Needs the image built from the branch under test (`midgectl.py up --build`).
The orphan's parent exits at once, so it is reparented to PID 1. With midge as
PID 1 nothing waits for it and it stays a zombie (`Z` in `ps`) for the life of
the container; with tini as PID 1 it is reaped when it exits.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

COMMAND = "sh -c 'sleep 2 >/dev/null 2>&1 &'; echo launched"
PROMPT = f"Use the bash tool to run exactly this command, then reply with only: done\n\n{COMMAND}"

results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool, evidence: str) -> None:
    results.append((name, "PASS" if ok else "FAIL", evidence))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}", flush=True)


def ps() -> list[list[str]]:
    out = midgectl._docker("exec", midgectl.CONTAINER, "ps", "-eo", "pid=,ppid=,stat=,comm=")
    return [line.split(None, 3) for line in out.splitlines() if line.strip()]


def main() -> int:
    try:
        midgectl.up_quiet()
        init = midgectl._docker("exec", midgectl.CONTAINER, "cat", "/proc/1/comm").strip()
        record("PID 1 is tini", init == "tini", f"/proc/1/comm={init!r}")

        frames = midgectl.prompt(PROMPT, timeout=120)
        calls = [f.get("arguments", {}).get("command") for f in frames
                 if isinstance(f, dict) and f.get("type") == "tool_call_end"
                 and f.get("name") == "bash"]
        record("the model ran the command", any("sleep 2" in (c or "") for c in calls),
               f"bash calls={calls}")

        time.sleep(5)  # the orphaned sleep has exited by now
        procs = ps()
        zombies = [p for p in procs if p[2].startswith("Z")]
        record("no zombie is left behind", not zombies,
               f"zombies={json.dumps(zombies)} processes={len(procs)}")
    except Exception as e:  # an e2e failure is a result too
        record("orphan_reaping", False, f"{type(e).__name__}: {e}")
    finally:
        midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)

    failed = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
