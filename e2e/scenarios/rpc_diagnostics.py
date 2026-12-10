#!/usr/bin/env python3
"""What midge declined is visible over RPC, not only on stderr: #211.

    python3 e2e/scenarios/rpc_diagnostics.py

One short model turn, for the runtime frame; everything else is answerable
without one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

LATE = "/tmp/late-extensions"
RAISING = "/opt/e2e/raising_hook"
results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool, evidence: str) -> None:
    results.append((name, "PASS" if ok else "FAIL", evidence))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}", flush=True)


def diagnostics() -> list[dict]:
    resp = midgectl.call("get_diagnostics", {}) or {}
    return resp.get("data", {}).get("diagnostics", [])


def check_startup() -> None:
    # `blind` names the `approve` hook source, which nothing loads here, and the
    # second directory does not exist yet.
    midgectl.up_quiet("--extension-dir", "/opt/e2e/extensions", "--extension-dir", LATE)
    found = diagnostics()
    profile = [d for d in found if d["event"].startswith("profile_")]
    source = [d for d in found if d["event"] == "extension_source_not_found"]
    record(
        "a dropped profile is in get_diagnostics with its subject fields",
        any(
            d["severity"] == "error"
            and d["scope"] == "startup"
            and d["fields"].get("profile") == "blind"
            and d["fields"].get("path", "").startswith("/opt/e2e/extensions/")
            for d in profile
        ),
        json.dumps(profile),
    )
    record(
        "a missing extension source is in get_diagnostics",
        any(d["fields"].get("path") == LATE for d in source),
        json.dumps(source),
    )


def check_reload() -> None:
    midgectl._docker(
        "exec", midgectl.CONTAINER, "sh", "-c",
        f"mkdir -p {LATE} && echo \"raise RuntimeError('no')\" > {LATE}/broken.py",
    )
    midgectl.send_raw(json.dumps({"id": "rl", "type": "reload", "targets": ["extensions"]}))
    frames = midgectl.read_new(timeout=20, until=midgectl.response_to("rl"))
    pushed = [f for f in frames if isinstance(f, dict) and f.get("type") == "diagnostic"]
    record(
        "reload pushes the import failure as a diagnostic frame",
        any(
            f["event"] == "extension_import_failed"
            and f["scope"] == "reload"
            and f["fields"].get("path") == f"{LATE}/broken.py"
            for f in pushed
        ),
        json.dumps(pushed),
    )
    retained = [d["event"] for d in diagnostics() if d["scope"] == "reload"]
    record(
        "get_diagnostics returns the reload's diagnostics",
        "extension_import_failed" in retained,
        json.dumps(retained),
    )


def check_failing_hooks() -> None:
    midgectl.up_quiet("--extension-dir", RAISING)
    start = [d for d in diagnostics() if d["event"] == "hook_handler_failed"]
    record(
        "a session_start hook failure before ready is a startup diagnostic",
        any(
            d["scope"] == "startup"
            and d["fields"].get("hook") == "raising_hook"
            and d["fields"].get("message") == "session_start fixture failure"
            for d in start
        ),
        json.dumps(start),
    )
    frames = midgectl.prompt("Reply with the single word: ok")
    pushed = [f for f in frames if isinstance(f, dict) and f.get("type") == "diagnostic"]
    settled = any(isinstance(f, dict) and f.get("type") == "agent_settled" for f in frames)
    record(
        "a turn_start hook failure during a real turn is pushed",
        settled
        and any(
            f["event"] == "hook_handler_failed"
            and f["scope"] == "runtime"
            and f["fields"].get("message") == "turn_start fixture failure"
            for f in pushed
        ),
        f"settled={settled} pushed={json.dumps(pushed)}",
    )


def main() -> int:
    for check in (check_startup, check_reload, check_failing_hooks):
        try:
            check()
        except Exception as e:
            record(check.__name__, False, f"{type(e).__name__}: {e}")
    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    failed = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
