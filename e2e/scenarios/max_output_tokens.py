#!/usr/bin/env python3
"""max_output_tokens from a model entry, a profile and a sub-agent reach the vendor (#166).

    python3 e2e/scenarios/max_output_tokens.py [--image midge-test] [--name NAME]

The model entry caps every response at 16 tokens (the Responses API minimum), so
a turn under a profile without its own cap ends with stop_reason "length". A
profile with a larger cap answers normally, which shows the override. The
sub-agent's cap is read from the log, from the child's first request, which is
short enough to escape payload truncation. Runs its own container over
`docker run -i`, so it shares no state with `midgectl`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl
from profile_switch_tools import Rpc

MODEL_CAP = 16
CHILD_CAP = 24
PROFILE_CAP = 4000

CONFIG = f"""[extensions]
enabled = false

[providers.openai]
kind = "openai"
api_key_env = "OPENAI_API_KEY"

[models."gpt-5.4-mini"]
provider = "openai"
max_output_tokens = {MODEL_CAP}
"""

EXT = f"""from midge.profiles import Profile
from midge.subagents import subagent


@subagent(
    description="Writes a long essay on a topic.",
    prompt="Write a long, detailed essay on the topic you are given.",
    max_output_tokens={CHILD_CAP},
)
async def probe(topic: str) -> str:
    return topic


TIGHT = Profile(name="tight", description="The model's cap.", prompt="Be brief.")
ROOMY = Profile(name="roomy", description="Its own cap.", prompt="Be brief.",
                max_output_tokens={PROFILE_CAP}, tools=("spawn_probe",))
"""


def _of(frames: list[dict], kind: str) -> list[dict]:
    return [f for f in frames if f.get("type") == kind]


def _stops(frames: list[dict]) -> list[str]:
    return [f.get("stop_reason", "") for f in _of(frames, "assistant_message_end")]


def _requests(name: str) -> list[str]:
    log = subprocess.run(
        ["docker", "exec", name, "cat", "/run/midge/midge.log"],
        capture_output=True,
        text=True,
    ).stdout
    return [ln for ln in log.splitlines() if "provider_request" in ln]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default="midge-e2e-max-output-tokens")
    p.add_argument("--env-file", default=str(midgectl.REPO / ".env"))
    args = p.parse_args()
    ext_dir = Path(tempfile.mkdtemp(prefix="max_output_tokens_ext_"))
    (ext_dir / "caps.py").write_text(EXT)
    cfg_dir = Path(tempfile.mkdtemp(prefix="max_output_tokens_cfg_"))
    (cfg_dir / "config.toml").write_text(CONFIG)

    subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
    rpc = Rpc(
        [
            "docker", "run", "-i", "--rm", "--name", args.name,
            "--env-file", args.env_file,
            "-v", f"{ext_dir}:/opt/ext:ro", "-v", f"{cfg_dir}:/work/.midge:ro",
            "--entrypoint", "midge", args.image,
            "--rpc", "--no-session", "--extension-dir", "/opt/ext", "--profile", "tight",
        ]
    )  # fmt: skip
    results = []
    try:
        rpc.until(lambda f: f.get("type") == "ready", timeout=60)
        listed = rpc.call({"id": "g", "type": "get_profiles"})
        caps = {x["name"]: x.get("max_output_tokens") for x in listed["data"]["profiles"]}
        results.append(
            (
                "get_profiles reports each profile's cap",
                caps == {"tight": None, "roomy": PROFILE_CAP},
                f"caps={caps}",
            )
        )

        rpc.send(
            {
                "id": "p1",
                "type": "prompt",
                "message": "Write a 300-word story about a lighthouse keeper.",
            }
        )
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        sent = _requests(args.name)
        cap_sent = bool(sent) and f"'max_output_tokens': {MODEL_CAP}" in sent[0]
        results.append(
            (
                "the model's cap is sent and the turn ends with stop_reason length",
                "length" in _stops(frames) and not _of(frames, "error") and cap_sent,
                f"stops={_stops(frames)} errors={_of(frames, 'error')} cap_sent={cap_sent}",
            )
        )

        switched = rpc.call({"id": "u", "type": "use_profile", "name": "roomy"})
        rpc.send({"id": "p2", "type": "prompt", "message": "Reply with the single word OK."})
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        results.append(
            (
                "after a length turn, the profile's larger cap lets the next turn finish",
                bool(switched.get("success"))
                and _stops(frames)[-1:] == ["stop"]
                and not _of(frames, "error"),
                f"stops={_stops(frames)} errors={[e.get('message', '')[:160] for e in _of(frames, 'error')]}",
            )
        )

        before = len(_requests(args.name))
        rpc.send(
            {
                "id": "p3",
                "type": "prompt",
                "message": "Call spawn_probe with topic 'rivers' and reply with what it returns.",
            }
        )
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        child = [ln for ln in _requests(args.name)[before:] if "Write a long, detailed essay" in ln]
        results.append(
            (
                "the sub-agent's own cap is sent with its request",
                bool(child)
                and f"'max_output_tokens': {CHILD_CAP}" in child[0]
                and bool(_of(frames, "tool_result"))
                and not _of(frames, "error"),
                f"child requests={len(child)} "
                f"tool results={[f.get('content', '')[:160] for f in _of(frames, 'tool_result')]}",
            )
        )
    except Exception as e:
        results.append(("scenario", False, f"{type(e).__name__}: {e}"))
    finally:
        if rpc.proc.stdin is not None:
            rpc.proc.stdin.close()
        subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
        rpc.proc.wait(timeout=30)
        shutil.rmtree(ext_dir, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)
    for name, ok, ev in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {ev}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([(r[0], "PASS" if r[1] else "FAIL") for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
