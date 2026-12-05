#!/usr/bin/env python3
"""A switch after a startup profile can grant tools the startup profile lacks (#176).

    python3 e2e/scenarios/profile_switch_tools.py [--image midge-test] [--name NAME]

Runs its own container over `docker run -i`, so it shares no state with
`midgectl`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

EXT = """from midge.profiles import Profile
from midge.tools import tool


@tool
async def finish_step(outcome: str) -> str:
    \"\"\"Report that the step is finished.\"\"\"
    return "Recorded."


STEP_A = Profile(name="step-a", description="A", prompt="Step A.",
                 tools=("bash", "write", "finish_step"))
STEP_B = Profile(name="step-b", description="B", prompt="Step B.",
                 tools=("read", "finish_step"))
"""

PROMPT = "Use the read tool to read /etc/hostname and reply with exactly what the tool returned."


class Rpc:
    def __init__(self, argv: list[str]) -> None:
        self.proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def send(self, frame: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

    def until(self, done, timeout: float = 180) -> list[dict]:
        assert self.proc.stdout is not None
        frames: list[dict] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                continue
            frames.append(frame)
            if done(frame):
                return frames
        raise TimeoutError(f"no matching frame; last={frames[-1:]}")

    def call(self, frame: dict) -> dict:
        self.send(frame)
        return self.until(lambda f: f.get("id") == frame["id"] and f.get("type") == "response")[-1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default="midge-e2e-profile-switch")
    p.add_argument("--env-file", default=str(midgectl.REPO / ".env"))
    args = p.parse_args()
    ext_dir = Path(tempfile.mkdtemp(prefix="profile_switch_"))
    (ext_dir / "steps.py").write_text(EXT)

    subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
    rpc = Rpc(
        [
            "docker",
            "run",
            "-i",
            "--rm",
            "--name",
            args.name,
            "--env-file",
            args.env_file,
            "-v",
            f"{ext_dir}:/opt/ext:ro",
            "--entrypoint",
            "midge",
            args.image,
            "--rpc",
            "--no-session",
            "--extension-dir",
            "/opt/ext",
            "--profile",
            "step-a",
        ]
    )
    results = []
    try:
        rpc.until(lambda f: f.get("type") == "ready", timeout=60)
        switched = rpc.call({"id": "u", "type": "use_profile", "name": "step-b"})
        tools = switched.get("data", {}).get("tools")
        results.append(
            (
                "use_profile step-b grants read",
                tools == ["finish_step", "read"],
                f"data.tools={tools}",
            )
        )
        rpc.send({"id": "p", "type": "prompt", "message": PROMPT})
        frames = rpc.until(lambda f: f.get("type") == "agent_settled")
        calls = [f.get("name") for f in frames if f.get("type") == "tool_call_end"]
        outputs = [f for f in frames if f.get("type") == "tool_result"]
        results.append(
            (
                "the model's read call runs",
                "read" in calls and bool(outputs) and not any(o.get("is_error") for o in outputs),
                f"calls={calls} results={[o.get('content', '')[:60] for o in outputs]}",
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
