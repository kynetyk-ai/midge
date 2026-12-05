#!/usr/bin/env python3
"""A profile's and a sub-agent's reasoning_effort reach the vendor (#196).

    python3 e2e/scenarios/reasoning_effort.py [--image midge-test] [--name NAME]

An unknown effort is the evidence that a value is sent: the vendor rejects the
request naming it. Runs its own container over `docker run -i`, so it shares no
state with `midgectl`.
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

BOGUS = "e2e-bogus"

EXT = f"""from midge.profiles import Profile
from midge.subagents import subagent


@subagent(
    description="Answers a trivial question.",
    prompt="Reply with the single word PONG.",
    reasoning_effort={BOGUS!r},
)
async def probe(question: str) -> str:
    return question


LOW = Profile(name="low", description="Low effort.", prompt="Be brief.",
              reasoning_effort="low", tools=("spawn_probe",))
BOGUS = Profile(name="bogus", description="Unknown effort.", prompt="Be brief.",
                reasoning_effort={BOGUS!r})
"""


def _of(frames: list[dict], kind: str) -> list[dict]:
    return [f for f in frames if f.get("type") == kind]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default="midge-e2e-reasoning-effort")
    p.add_argument("--env-file", default=str(midgectl.REPO / ".env"))
    args = p.parse_args()
    ext_dir = Path(tempfile.mkdtemp(prefix="reasoning_effort_"))
    (ext_dir / "effort.py").write_text(EXT)

    subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
    rpc = Rpc(
        [
            "docker", "run", "-i", "--rm", "--name", args.name,
            "--env-file", args.env_file, "-v", f"{ext_dir}:/opt/ext:ro",
            "--entrypoint", "midge", args.image,
            "--rpc", "--no-session", "--extension-dir", "/opt/ext", "--profile", "low",
        ]
    )  # fmt: skip
    results = []
    try:
        rpc.until(lambda f: f.get("type") == "ready", timeout=60)
        listed = rpc.call({"id": "g", "type": "get_profiles"})
        efforts = {x["name"]: x.get("reasoning_effort") for x in listed["data"]["profiles"]}
        results.append(
            (
                "get_profiles reports each profile's effort",
                efforts == {"low": "low", "bogus": BOGUS},
                f"efforts={efforts}",
            )
        )

        rpc.send({"id": "p1", "type": "prompt", "message": "Reply with the single word OK."})
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        log = subprocess.run(
            ["docker", "exec", args.name, "cat", "/run/midge/midge.log"],
            capture_output=True,
            text=True,
        ).stdout
        sent = [ln for ln in log.splitlines() if "provider_request" in ln]
        results.append(
            (
                "under the low profile the request carries effort low and succeeds",
                not _of(frames, "error")
                and bool(sent)
                and "'reasoning': {'effort': 'low'}" in sent[-1],
                f"errors={_of(frames, 'error')} "
                f"reasoning in body={'reasoning' in (sent[-1] if sent else '')}",
            )
        )

        rpc.send(
            {
                "id": "p2",
                "type": "prompt",
                "message": "Call spawn_probe with question 'ping' and reply with what it returns.",
            }
        )
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        child = [f for f in _of(frames, "tool_result") if BOGUS in f.get("content", "")]
        results.append(
            (
                "the sub-agent's own effort is sent with its request",
                bool(child),
                f"tool results={[f.get('content', '')[:160] for f in _of(frames, 'tool_result')]}",
            )
        )

        switched = rpc.call({"id": "u", "type": "use_profile", "name": "bogus"})
        rpc.send({"id": "p3", "type": "prompt", "message": "Reply with the single word OK."})
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        errors = [f.get("message", "") for f in _of(frames, "error")]
        results.append(
            (
                "after use_profile the new profile's effort is sent",
                bool(switched.get("success")) and any(BOGUS in e for e in errors),
                f"errors={[e[:160] for e in errors]}",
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
    for name, ok, ev in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {ev}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    print(json.dumps([(r[0], "PASS" if r[1] else "FAIL") for r in results]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
