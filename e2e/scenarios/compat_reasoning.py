#!/usr/bin/env python3
"""A thinking model's streamed reasoning shows in midge's log (#165).

    python3 e2e/scenarios/compat_reasoning.py [--image midge-test] [--model MODEL]
        [--base-url http://host.docker.internal:11434/v1]

Needs a thinking model served by Ollama on the host. Runs two containers of its
own over `docker run -i`, sharing no state with `midgectl` and sending no API key.
The second loads a hook that caps `max_tokens`, so the model spends the whole
budget thinking and the reply has no visible content.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl
from profile_switch_tools import Rpc

CAP = 32

EXT = f"""from midge.hooks import ProviderRequestResult


def register_hooks(hooks):
    hooks.on("before_provider_request", cap)


def cap(event, ctx):
    return ProviderRequestResult(kwargs={{**event.kwargs, "max_tokens": {CAP}}})
"""

PROMPT = "What is 17 * 23? Think it through, then reply with only the number."


def _run(args: argparse.Namespace, name: str, ext_dir: Path | None) -> tuple[list[dict], str]:
    """One prompt in a fresh container; its frames and midge's log."""
    mount = ["-v", f"{ext_dir}:/opt/ext:ro"] if ext_dir else []
    flags = ["--extension-dir", "/opt/ext"] if ext_dir else []
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    rpc = Rpc(
        [
            "docker", "run", "-i", "--rm", "--name", name,
            "--add-host", "host.docker.internal:host-gateway",
            "-e", f"MIDGE_MODEL={args.model}",
            "-e", "MIDGE_PROVIDER=openai-compatible",
            "-e", f"OPENAI_BASE_URL={args.base_url}",
            *mount, "--entrypoint", "midge", args.image,
            "--rpc", "--no-session", *flags,
        ]
    )  # fmt: skip
    try:
        rpc.until(lambda f: f.get("type") == "ready", timeout=60)
        rpc.send({"id": "p", "type": "prompt", "message": PROMPT})
        frames = rpc.until(lambda f: f.get("type") == "agent_settled", timeout=600)
        log = subprocess.run(
            ["docker", "exec", name, "cat", "/run/midge/midge.log"],
            capture_output=True,
            text=True,
        ).stdout
        return frames, log
    finally:
        if rpc.proc.stdin is not None:
            rpc.proc.stdin.close()
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        rpc.proc.wait(timeout=30)


def _lines(log: str, event: str) -> list[str]:
    return [ln for ln in log.splitlines() if f" {event} " in f" {ln} "]


def _reasoning_chars(line: str) -> int:
    m = re.search(r"reasoning_chars=(\d+)", line)
    return int(m.group(1)) if m else 0


def _errors(frames: list[dict]) -> list[dict]:
    return [f for f in frames if f.get("type") == "error"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default="midge-e2e-compat-reasoning")
    p.add_argument("--model", default="inkling-2-mini:26b-a5b")
    p.add_argument("--base-url", default="http://host.docker.internal:11434/v1")
    args = p.parse_args()
    ext_dir = Path(tempfile.mkdtemp(prefix="compat_reasoning_"))
    (ext_dir / "cap.py").write_text(EXT)

    results = []
    try:
        frames, log = _run(args, args.name, None)
        responses = _lines(log, "provider_response")
        results.append(
            (
                "an answered request logs its reasoning length at DEBUG",
                not _errors(frames)
                and bool(responses)
                and _reasoning_chars(responses[-1]) > 0,
                f"errors={_errors(frames)[:1]} provider_response={responses[-1:]}",
            )
        )
        empty = _lines(log, "provider_response_no_visible_content")
        results.append(
            (
                "an answered request is not reported as having no visible content",
                not empty and not _lines(log, "turn_ended_empty"),
                f"no_visible_content={empty}",
            )
        )

        frames, log = _run(args, args.name + "-capped", ext_dir)
        empty = _lines(log, "provider_response_no_visible_content")
        results.append(
            (
                f"a reply cut off at max_tokens={CAP} while thinking is logged at INFO",
                not _errors(frames) and bool(empty) and _reasoning_chars(empty[-1]) > 0,
                f"errors={_errors(frames)[:1]} no_visible_content={empty[-1:]} "
                f"provider_response={_lines(log, 'provider_response')[-1:]}",
            )
        )
        ended = _lines(log, "turn_ended_empty")
        results.append(
            ("the turn that ended on it says so", bool(ended), f"turn_ended_empty={ended[-1:]}")
        )
    except Exception as e:
        results.append(("scenario", False, f"{type(e).__name__}: {e}"))
    finally:
        shutil.rmtree(ext_dir, ignore_errors=True)
    for name, ok, ev in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {ev}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([(r[0], "PASS" if r[1] else "FAIL") for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
