#!/usr/bin/env python3
"""RPC over a real pipe: the pipe writer, backpressure, and shutdown on EOF (#182).

    python3 e2e/scenarios/rpc_pipe_transport.py [--image midge-test] [--name NAME]

The `midgectl` container reads from a FIFO and writes to a file, so midge takes
the blocking-file writer and only ever stops on SIGTERM. This runs the image's
own entrypoint over `docker run -i` (`MIDGE_E2E_TRANSPORT=pipe`), the stdio a
real client hands midge. No model is called.

Backpressure: commands are sent while nothing reads stdout, until the pipe
inside the container is full (measured with FIONREAD on midge's fd 1). One more
command must still be dispatched, which `midge.log` shows, and every response
must then arrive whole and in order.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import midgectl

BATCH = 500
MAX_BATCHES = 100
PIPE_FULL = 60_000

# Run inside the container as root: bytes waiting in the pipe on midge's stdout.
# midge is the only process whose parent is tini (PID 1). Opening a pipe through
# /proc gives a read end, and FIONREAD counts without consuming.
PENDING = """
import fcntl, os, struct, termios
def ppid(p):
    return open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1]
pid = next(p for p in os.listdir("/proc") if p.isdigit() and p != "1" and ppid(p) == "1")
fd = os.open(f"/proc/{pid}/fd/1", os.O_RDONLY | os.O_NONBLOCK)
print(struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\\0" * 4))[0])
"""

results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool, evidence: str) -> None:
    results.append((name, "PASS" if ok else "FAIL", evidence))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}", flush=True)


class Pipe:
    """`docker run -i` with a reader thread that can be paused."""

    def __init__(self, argv: list[str]) -> None:
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lines: queue.Queue[bytes] = queue.Queue()
        self.reading = threading.Event()
        self.reading.set()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        while True:
            self.reading.wait()
            line = self.proc.stdout.readline()
            if not line:
                return
            self.lines.put(line)

    def send(self, lines: list[bytes], timeout: float = 30) -> bool:
        """Write in a thread, so a server that stopped reading stdin is a result, not a hang."""
        assert self.proc.stdin is not None
        stdin = self.proc.stdin

        def write() -> None:
            stdin.write(b"".join(lines))
            stdin.flush()

        t = threading.Thread(target=write, daemon=True)
        t.start()
        t.join(timeout)
        return not t.is_alive()

    def frames_until(self, done, timeout: float) -> list[dict | str]:
        frames: list[dict | str] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                continue
            new, _ = midgectl.split_frames(line.rstrip(b"\n") + b"\n")
            frames += new
            if any(midgectl.matches(f, done) for f in new):
                break
        return frames


def pending(name: str) -> int:
    out = subprocess.run(
        ["docker", "exec", name, "python3", "-c", PENDING], capture_output=True, text=True
    )
    return int(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else -1


def get_state(i: int) -> bytes:
    return (json.dumps({"id": f"g{i}", "type": "get_state"}) + "\n").encode()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=midgectl.IMAGE)
    p.add_argument("--name", default="midge-e2e-pipe")
    p.add_argument("--env-file", default=str(midgectl.REPO / ".env"))
    args = p.parse_args()

    run_dir = Path(tempfile.mkdtemp(prefix="rpc_pipe_"))
    log = run_dir / "midge.log"
    subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)
    env = ["--env-file", args.env_file] if Path(args.env_file).exists() else []
    pipe = Pipe([
        "docker", "run", "-i", "--rm", "--name", args.name, *env,
        "-e", "MIDGE_E2E_TRANSPORT=pipe", "-v", f"{run_dir}:/run/midge",
        args.image, "--no-session",
    ])
    try:
        first = pipe.frames_until("ready", timeout=60)
        record("ready arrives over the pipe",
               bool(first) and isinstance(first[0], dict) and first[0].get("type") == "ready",
               json.dumps(first[:1]))
        text = log.read_text() if log.exists() else ""
        record("midge uses the pipe writer", "rpc_writer mode=pipe" in text,
               f"mode=pipe logged={'rpc_writer mode=pipe' in text} "
               f"mode=blocking logged={'rpc_writer mode=blocking' in text}")

        pipe.reading.clear()
        sent = 0
        queued = -1
        stdin_ok = True
        for _ in range(MAX_BATCHES):
            stdin_ok = pipe.send([get_state(sent + i) for i in range(BATCH)])
            sent += BATCH
            time.sleep(0.5)
            queued = pending(args.name)
            if not stdin_ok or queued >= PIPE_FULL:
                break
        record("the pipe fills while the client is not reading",
               stdin_ok and queued >= PIPE_FULL,
               f"{queued} bytes queued after {sent} commands; stdin writable={stdin_ok}")

        pipe.send([b'{"id":"late","type":"get_state"}\n'])
        deadline = time.monotonic() + 10
        dispatched = False
        while not dispatched and time.monotonic() < deadline:
            dispatched = "id=late" in log.read_text()
            time.sleep(0.25)
        record("a command is still dispatched with the pipe full", dispatched,
               f"rpc_command id=late in midge.log={dispatched} pending={pending(args.name)}")

        pipe.reading.set()
        frames = pipe.frames_until(midgectl.response_to("late"), timeout=120)
        ids = [f.get("id") for f in frames if isinstance(f, dict) and f.get("type") == "response"]
        expected = [f"g{i}" for i in range(sent)] + ["late"]
        broken = [f for f in frames if not isinstance(f, dict)]
        record("every response arrives whole and in order", ids == expected and not broken,
               f"{len(ids)}/{len(expected)} responses, in order={ids == expected}, "
               f"non-JSON lines={len(broken)}")

        assert pipe.proc.stdin is not None
        pipe.proc.stdin.close()
        try:
            code = pipe.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            code = None
        text = log.read_text() if log.exists() else ""
        record("closing stdin ends midge cleanly", code == 0 and "rpc_signal" not in text,
               f"exit={code} signal logged={'rpc_signal' in text}")
    except Exception as e:  # an e2e failure is a result too
        record("rpc_pipe_transport", False, f"{type(e).__name__}: {e}")
    finally:
        subprocess.run(["docker", "rm", "-f", args.name], capture_output=True)

    failed = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed  (logs: {run_dir})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
