#!/usr/bin/env python3
"""RPC into a Docker Sandbox over `sbx exec -i`, with no FIFO and no TTY.

    python3 e2e/scenarios/sandbox_rpc.py            # create, probe, remove
    python3 e2e/scenarios/sandbox_rpc.py --keep     # leave the sandbox for a look

Unlike the other scenarios this does not use the e2e container: it builds the
real kit in `sandbox/midge/` and talks to it the way an embedder would. The
kit installs midge from the commit in `midge.yaml`, so the *server* is that
release; the *client* (`midge.rpc.client`) is this checkout's. A second
sandbox, created with `--clone`, checks what the `sandbox-env` skill says about
the two workspace modes.

Needs `sbx` and a running Docker daemon. The real-model turn needs the OpenAI
secret (`sbx secret set openai`); without it the turn reaches OpenAI through
the proxy with the placeholder key, and the check is reported as SKIP.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _vendored_client():
    # Loaded by path, the way a host that vendors the file would: importing the
    # `midge` package needs it installed, and the client must not.
    spec = importlib.util.spec_from_file_location("midge_client", ROOT / "src/midge/rpc/client.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MidgeClient = _vendored_client().MidgeClient

NAME = "midge-e2e-sandbox-rpc"
CLONE_NAME = "midge-e2e-sandbox-clone"
KIT = ROOT / "sandbox" / "midge"
WORKSPACE = ROOT / "e2e" / ".state" / "sandbox-ws"
FIRST_LINE = "toybox sandbox probe 5521"

results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"{status:<5} {name}  {detail}", flush=True)


def check(ok: bool, name: str, detail: str = "") -> None:
    report("PASS" if ok else "FAIL", name, detail)


def sbx(*args: str, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbx", "--no-input", *args], capture_output=True, text=True, timeout=timeout)


def rpc_command() -> list[str]:
    return ["sbx", "exec", "-i", "--no-progress", NAME, "midge", "--rpc"]


def midge_pids() -> str:
    out = sbx("exec", "--no-progress", NAME, "bash", "-c",
              "pgrep -a -f 'midge --rpc' | grep -v pgrep || true", timeout=60)
    return out.stdout.strip()


class Raw:
    """Bytes in, bytes out — for what the client would hide (framing, CRLF)."""

    def __init__(self) -> None:
        self.p = subprocess.Popen(rpc_command(), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lines: list[bytes] = []
        self.cv = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.p.stdout is not None
        for line in self.p.stdout:
            with self.cv:
                self.lines.append(line)
                self.cv.notify_all()

    def send(self, raw: bytes) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(raw + b"\n")
        self.p.stdin.flush()

    def wait_for(self, pred, timeout: float = 120) -> dict | None:
        deadline = time.monotonic() + timeout
        with self.cv:
            while True:
                for line in self.lines:
                    try:
                        frame = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if pred(frame):
                        return frame
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self.cv.wait(left)

    def call(self, cid: str, obj: dict, timeout: float = 120) -> dict | None:
        self.send(json.dumps({"id": cid, **obj}).encode())
        return self.wait_for(lambda f: f.get("type") == "response" and f.get("id") == cid, timeout)


def setup() -> bool:
    if shutil.which("sbx") is None:
        report("SKIP", "sbx is not installed")
        return False
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)
    (WORKSPACE / "README.md").write_text(f"{FIRST_LINE}\n\nA workspace for sandbox_rpc.py.\n")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.email=e2e@example.com", "-c", "user.name=e2e",
                 "commit", "-qm", "init"]):
        subprocess.run(cmd, cwd=WORKSPACE, check=True)
    sbx("rm", "--force", NAME, timeout=120)
    t0 = time.monotonic()
    created = sbx("create", "--name", NAME, str(KIT), str(WORKSPACE))
    check(created.returncode == 0, "sbx create from the kit",
          f"{time.monotonic() - t0:.0f}s" if created.returncode == 0 else created.stdout[-400:] + created.stderr[-400:])
    return created.returncode == 0


def pinned_commit() -> None:
    ref = re.search(r"^\s*default:\s*([0-9a-f]{40})", (KIT / "midge.yaml").read_text(), re.M)
    head = sbx("exec", "--no-progress", NAME, "git", "-c", "safe.directory=*", "-C", "/opt/midge",
               "rev-parse", "HEAD", timeout=60).stdout.strip()
    check(bool(ref) and head == (ref.group(1) if ref else None),
          "the image's midge is the commit pinned in midge.yaml",
          f"pinned={ref.group(1) if ref else None} HEAD={head}")


def workspace_modes() -> None:
    skill = (KIT / "skills" / "sandbox-env" / "SKILL.md").read_text()
    probe = re.search(r"`(test -d /run/sandbox/source[^`]*)`", skill)
    if probe is None:
        check(False, "the sandbox-env skill names a mode check")
        return
    mounted = sbx("exec", "--no-progress", NAME, "bash", "-c", probe.group(1), timeout=60)
    check(mounted.stdout.strip() == "mounted", "the skill's mode check says mounted for a mount",
          mounted.stdout.strip())
    sbx("rm", "--force", CLONE_NAME, timeout=120)
    created = sbx("create", "--clone", "--name", CLONE_NAME, str(KIT), str(WORKSPACE))
    if created.returncode != 0:
        check(False, "sbx create --clone from the kit", created.stdout[-400:] + created.stderr[-400:])
        return
    try:
        cloned = sbx("exec", "--no-progress", CLONE_NAME, "bash", "-c", probe.group(1), timeout=60)
        origin = sbx("exec", "--no-progress", CLONE_NAME, "git", "remote", "get-url", "origin",
                     timeout=60)
        check(cloned.stdout.strip() == "clone" and origin.stdout.strip() == "/run/sandbox/source",
              "the skill's mode check says clone under --clone",
              f"check={cloned.stdout.strip()} origin={origin.stdout.strip()}")
    finally:
        sbx("rm", "--force", CLONE_NAME, timeout=180)


def raw_session() -> None:
    raw = Raw()
    first = raw.wait_for(lambda f: True, 180)
    check(bool(first and first.get("type") == "ready"), "ready is the first frame", json.dumps(first))

    raw.send(b"{not json")
    check(raw.wait_for(lambda f: f.get("command") == "parse") is not None,
          "a malformed line is refused and midge keeps serving")

    big = "x" * (5 * 1024 * 1024)
    ok = raw.call("big1", {"type": "set_system_prompt", "prompt": big})
    back = raw.call("big2", {"type": "get_system_prompt"})
    size = len(back["data"]["base"]) if back and back.get("success") else -1
    check(bool(ok and ok["success"]) and size == len(big), "5 MiB in and 5 MiB out, one line each",
          f"base={size}")

    raw.send(b'{"type":"get_state","pad":"' + b"y" * (17 * 1024 * 1024) + b'"}')
    refused = raw.wait_for(lambda f: f.get("command") == "parse" and "exceeds" in f.get("error", ""))
    after = raw.call("after", {"type": "get_state"})
    check(bool(refused and after and after["success"]), "a 17 MiB line is refused and the next command works")

    bad = [ln for ln in raw.lines if not ln.lstrip().startswith(b"{")]
    crlf = [ln for ln in raw.lines if ln.endswith(b"\r\n")]
    check(not bad and not crlf, "stdout is JSON lines only, LF-terminated (no TTY in the way)",
          f"{len(raw.lines)} lines, non-JSON={len(bad)}, CRLF={len(crlf)}")

    assert raw.p.stdin is not None
    t0 = time.monotonic()
    raw.p.stdin.close()
    try:
        code: int | None = raw.p.wait(30)
    except subprocess.TimeoutExpired:
        code = None
    time.sleep(2)
    left = midge_pids()
    check(code == 0 and not left, "closing stdin ends midge in the sandbox",
          f"exit={code} after {time.monotonic() - t0:.1f}s, left={left!r}")


def killed_client(sig: signal.Signals) -> None:
    raw = Raw()
    raw.wait_for(lambda f: f.get("type") == "ready", 180)
    raw.p.send_signal(sig)
    try:
        raw.p.wait(30)
    except subprocess.TimeoutExpired:
        raw.p.kill()
    time.sleep(3)
    left = midge_pids()
    check(not left, f"a client killed with {sig.name} takes midge with it", f"left={left!r}")
    if left:
        sbx("exec", "--no-progress", NAME, "pkill", "-f", "midge --rpc", timeout=60)


def client_session() -> None:
    with MidgeClient(rpc_command(), timeout=180) as client:
        check(client.protocol == 1, "MidgeClient connects through sbx exec",
              f"midge {client.version}, protocol {client.protocol}")
        state = client.get_state()
        session = state.get("session") or ""
        check(session.startswith(str(WORKSPACE.resolve())) or session.startswith(str(WORKSPACE)),
              "the session is written into the mounted project", session)

        frames = list(client.prompt(
            "Use the read tool on README.md and reply with its first line, verbatim."
        ))
        check(frames[-1]["type"] == "agent_settled", "the turn ends with agent_settled",
              f"{len(frames)} frames")
        errors = [f for f in frames if f["type"] == "error"]
        if errors and "401" in errors[0].get("message", ""):
            report("SKIP", "a real-model turn with a tool call",
                   "OpenAI refused the key (401); the proxy path did reach OpenAI. Check that "
                   "`sbx secret ls` has a global openai secret holding only the key, and that the "
                   "kit has a binding (`sbx create` warns 'no binding authorizes openai' if not)")
        else:
            tools = [f for f in frames if f["type"] == "tool_result" and "agent" not in f]
            text = "".join(f["delta"] for f in frames if f["type"] == "assistant_text_delta")
            check(any(FIRST_LINE in t["content"] for t in tools) and FIRST_LINE in text,
                  "a real-model turn reads the mounted project",
                  f"tools={[t.get('tool_call_id') for t in tools]} text={text[:80]!r} errors={errors[:1]}")
        check(all("\x1b" not in line for line in client.stderr_tail()),
              "server stderr reaches the host escaped", f"{len(client.stderr_tail())} lines captured")
    on_host = sorted((WORKSPACE / ".midge" / "sessions").glob("*.jsonl"))
    check(bool(on_host), "transcripts are visible on the host", f"{len(on_host)} files")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", action="store_true", help="leave the sandbox running")
    args = parser.parse_args()
    if not setup():
        return 1 if any(s == "FAIL" for s, _, _ in results) else 0
    try:
        pinned_commit()
        workspace_modes()
        raw_session()
        killed_client(signal.SIGTERM)
        killed_client(signal.SIGKILL)
        client_session()
    finally:
        if not args.keep:
            sbx("rm", "--force", NAME, timeout=180)
    failed = [r for r in results if r[0] == "FAIL"]
    print(f"\n{len(results)} checks: {len(failed)} failed, "
          f"{sum(r[0] == 'SKIP' for r in results)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
