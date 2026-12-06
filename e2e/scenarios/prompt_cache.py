#!/usr/bin/env python3
"""OpenAI prompt caching: a session's requests carry one `prompt_cache_key` and hit the cache.

    python3 e2e/scenarios/prompt_cache.py [--image midge-test] [check-name ...]

Each check starts its own container and sends two prompts in one session. The
first prompt is long enough to clear OpenAI's 1024-token caching minimum on its
own, so the second request's prefix is cacheable whatever the system prompt is.
The log's payload cap is raised so the whole request body is visible.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

results: list[tuple[str, str, str]] = []

# About 1800 tokens of text that differs line by line, so nothing compresses it away.
LONG_PROMPT = (
    "Below is a numbered inventory. Do not summarise it. Reply with the single word: ok.\n\n"
    + "\n".join(
        f"Item {i}: crate {i * 7 % 101} holds {i * 13 % 97} brass fittings, "
        f"{i * 3 % 89} copper elbows and {i * 11 % 83} steel washers."
        for i in range(1, 121)
    )
)


def record(name: str, ok: bool, evidence: str) -> None:
    results.append((name, "PASS" if ok else "FAIL", evidence))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}", flush=True)


def start(env: dict[str, str]) -> None:
    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    env = {"MIDGE_LOG_PAYLOAD_CHARS": "200000", **env}
    flags = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
    midgectl._docker(
        "run", "-d", "--name", midgectl.CONTAINER, "--env-file", str(midgectl.REPO / ".env"),
        *flags, midgectl.IMAGE,
    )
    midgectl._set_offset(1)
    time.sleep(2)


def usage_of(frames: list) -> dict | None:
    ends = [f for f in frames if isinstance(f, dict) and f.get("type") == "assistant_message_end"]
    return ends[-1].get("usage") if ends else None


def session_stem() -> str:
    state = midgectl.call("get_state", {})
    assert state and state["success"], state
    return Path(state["data"]["session"]).stem


def sent_keys() -> list[str]:
    log = midgectl._docker("exec", midgectl.CONTAINER, "cat", f"{midgectl.RUN}/midge.log")
    requests = [ln for ln in log.splitlines() if "provider_request" in ln]
    return [m.group(1) for ln in requests if (m := re.search(r"'prompt_cache_key': '([^']*)'", ln))]


def two_turns(label: str, env: dict[str, str]) -> None:
    start(env)
    first = usage_of(midgectl.prompt(LONG_PROMPT))
    record(f"{label}: first turn reports usage over 1024 input tokens",
           isinstance(first, dict) and first["input"] > 1024, json.dumps(first))
    time.sleep(2)
    second = usage_of(midgectl.prompt("Reply with the single word: done."))
    record(f"{label}: second turn reports cached tokens > 0",
           isinstance(second, dict) and second["cached"] > 0, json.dumps(second))

    stem = session_stem()
    keys = sent_keys()
    record(f"{label}: every request carried the session's file stem as prompt_cache_key",
           len(keys) == 2 and bool(stem) and set(keys) == {stem},
           f"stem={stem!r} keys={keys}")


def check_responses_adapter() -> None:
    two_turns("openai", {})


def check_chat_completions_on_openai() -> None:
    two_turns("openai-compatible at api.openai.com",
              {"MIDGE_PROVIDER": "openai-compatible",
               "OPENAI_BASE_URL": "https://api.openai.com/v1"})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("checks", nargs="*")
    args = p.parse_args()
    midgectl.IMAGE = args.image
    checks = (check_responses_adapter, check_chat_completions_on_openai)
    only = args.checks
    for check in checks:
        if only and check.__name__ not in only:
            continue
        try:
            check()
        except Exception as e:
            record(check.__name__, False, f"{type(e).__name__}: {e}")
    midgectl._docker("rm", "-f", midgectl.CONTAINER, check=False)
    failed = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([r[:2] for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
