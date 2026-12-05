#!/usr/bin/env python3
"""What a plain RPC startup logs about skill directories that do not exist.

    python3 e2e/scenarios/startup_log.py [--image midge-test]

Starts midge in its own container with stdin closed, so it starts, finds EOF
and exits, then prints its log. No model call is made.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

NAMED = "/opt/named-skills"
LOG = "/tmp/midge.log"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="midge-test")
    image = p.parse_args().image
    script = f"cd /tmp && midge --rpc --skill-dir {NAMED} </dev/null >/dev/null 2>&1; cat {LOG}"
    proc = subprocess.run(
        ["docker", "run", "--rm", "--name", f"midge-startup-log-{os.getpid()}",
         "-e", f"MIDGE_LOG_FILE={LOG}", "-e", "MIDGE_LOG_LEVEL=DEBUG",
         "--entrypoint", "sh", image, "-c", script],
        capture_output=True, text=True, timeout=120,
    )
    lines = [ln for ln in proc.stdout.splitlines() if "skill_source_not_found" in ln]
    warned = [ln for ln in lines if " WARNING " in ln]
    debug = [ln for ln in lines if " DEBUG " in ln]
    results = [
        ("midge started and wrote a log", bool(proc.stdout.strip()),
         f"exit={proc.returncode} log_lines={len(proc.stdout.splitlines())}"),
        ("a missing --skill-dir warns", any(NAMED in ln for ln in warned),
         next((ln[-90:] for ln in warned if NAMED in ln), "no WARNING for the named dir")),
        ("missing default dirs do not warn", not [ln for ln in warned if NAMED not in ln],
         f"default-dir WARNING lines={[ln.split('path=')[-1] for ln in warned if NAMED not in ln]}"),
        ("missing default dirs log at DEBUG", bool(debug),
         f"DEBUG paths={[ln.split('path=')[-1] for ln in debug]}"),
    ]
    for name, ok, ev in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {ev}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([(r[0], "PASS" if r[1] else "FAIL") for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
