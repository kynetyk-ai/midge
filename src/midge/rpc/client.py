"""Client for `midge --rpc`.

Standard library only: a program that embeds midge speaks to it over a pipe
and should not need midge's dependencies. The wire protocol is `docs/rpc.md`.

Everything that comes back over the pipe is untrusted. midge usually runs in a
sandbox precisely because the agent may be steered by what it reads, and the
agent controls its own output, so the client bounds every line it reads and
never lets the server's stderr reach the host's terminal unfiltered.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from queue import Empty, Queue
from typing import IO, Any

_logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOLS: frozenset[int] = frozenset({1})

# Four times what midge accepts *in* (16 MiB): a legitimate response such as
# `get_messages` can outgrow any one command, but a hostile server must not be
# able to make the host buffer without bound.
MAX_FRAME_BYTES = 64 * 1024 * 1024
STDERR_LINES = 200
_STDERR_LINE_BYTES = 8192


class ProtocolError(Exception):
    """The server did not send a valid ready frame, or uses an unsupported protocol."""


class CommandError(Exception):
    """The server responded with success: false."""

    def __init__(self, command: str, error: str) -> None:
        self.command = command
        self.error = error
        super().__init__(f"{command}: {error}")


class MidgeClient:
    """Talk to a `midge --rpc` subprocess over stdio pipes.

    Use as a context manager, or call `close()` when done.

    The server's stderr is captured, not inherited: `stderr_tail()` returns its
    last lines with control characters escaped, so a sandboxed agent cannot
    write terminal escape sequences to whoever is running the host.
    """

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        if command is None:
            exe = shutil.which("midge")
            command = [exe, "--rpc"] if exe else [sys.executable, "-m", "midge", "--rpc"]

        self._proc = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if isinstance(cwd, Path) else cwd,
            env=dict(env) if env else None,
        )
        self._timeout = timeout
        self._max_frame = max_frame_bytes
        self._stderr: deque[str] = deque(maxlen=STDERR_LINES)
        assert self._proc.stderr is not None
        stderr_reader = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        stderr_reader.start()
        self._id_counter = 0
        self._waiters: dict[str, Queue[dict[str, Any]]] = {}
        self._waiters_lock = threading.Lock()
        self._events: Queue[dict[str, Any] | None] = Queue()
        self._closed = False

        # Read the ready frame synchronously
        assert self._proc.stdout is not None
        try:
            ready_frame = _read_ready(self._proc.stdout, timeout, max_frame_bytes)
        except ProtocolError as e:
            self._proc.kill()
            self._proc.wait()
            # A server that died before `ready` usually said why on stderr.
            stderr_reader.join(timeout=1.0)
            tail = self.stderr_tail()
            if tail:
                raise ProtocolError(f"{e}; server stderr: {tail[-1]}") from None
            raise

        proto = ready_frame.get("protocol")
        if proto not in SUPPORTED_PROTOCOLS:
            self._proc.terminate()
            self._proc.wait()
            raise ProtocolError(
                f"midge speaks protocol {proto}; this client knows {sorted(SUPPORTED_PROTOCOLS)}"
            )

        self.ready: dict[str, Any] = ready_frame
        self.protocol: int = proto
        self.version: str = ready_frame.get("midge", "")

        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self._proc.stdout is not None
        while True:
            try:
                line = _read_frame(self._proc.stdout, self._max_frame)
            except _FrameTooLong as e:
                # Dropped rather than fatal: the stream is back on a line
                # boundary, and a request waiting on this frame times out.
                _logger.warning("rpc_client_frame_too_long size=%d limit=%d", e.size, e.limit)
                continue
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                frame = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(frame, dict):
                self._dispatch(frame)

        self._events.put(None)

    def _drain_stderr(self, err: IO[bytes]) -> None:
        while True:
            chunk = err.readline(_STDERR_LINE_BYTES)
            if not chunk:
                return
            self._stderr.append(_printable(chunk.decode("utf-8", errors="replace").rstrip("\r\n")))

    def stderr_tail(self) -> list[str]:
        """The server's most recent stderr lines, control characters escaped."""
        return list(self._stderr)

    def _dispatch(self, frame: dict[str, Any]) -> None:
        if frame.get("type") == "response" and "id" in frame:
            waited = False
            with self._waiters_lock:
                q = self._waiters.pop(frame["id"], None)
                waited = q is not None
            if waited:
                assert q is not None
                q.put(frame)
        else:
            self._events.put(frame)

    def _next_id(self) -> str:
        self._id_counter += 1
        return str(self._id_counter)

    def request(self, type: str, **params: Any) -> Any:
        """Send a command and wait for its response.

        Returns the `data` field, or `None` when the response has no data.
        Raises `CommandError` on failure, `TimeoutError` on timeout.
        """
        assert self._proc.stdin is not None
        rid = self._next_id()
        q: Queue = Queue()
        with self._waiters_lock:
            self._waiters[rid] = q
        payload = json.dumps({"id": rid, "type": type, **params})
        self._proc.stdin.write(payload.encode("utf-8") + b"\n")
        self._proc.stdin.flush()
        try:
            frame = q.get(timeout=self._timeout)
        except Empty:
            with self._waiters_lock:
                self._waiters.pop(rid, None)
            raise TimeoutError(f"no response for {type!r} within {self._timeout}s") from None
        if not frame.get("success", True):
            raise CommandError(frame.get("command", type), frame.get("error", "unknown error"))
        return frame.get("data")

    def steer(self, message: str) -> str:
        """Inject a steering message into the running turn. Returns queue_id."""
        data = self.request("steer", message=message)
        return data["queue_id"]

    def follow_up(self, message: str) -> str:
        """Queue a follow-up message after the current turn. Returns queue_id."""
        data = self.request("follow_up", message=message)
        return data["queue_id"]

    def prompt(self, message: str) -> Iterator[dict[str, Any]]:
        """Submit a prompt and yield event frames until the agent settles."""
        self.request("prompt", message=message)
        while True:
            frame = self._events.get()
            if frame is None:
                raise ConnectionError("midge exited before agent_settled")
            yield frame
            if frame.get("type") == "agent_settled":
                return

    def set_host_requests(self, kinds: list[str]) -> list[str]:
        """Declare the request kinds this host answers; an empty list turns them off."""
        data = self.request("set_host_requests", kinds=kinds)
        return data["kinds"]

    def respond(self, request_id: str, payload: Any = None, *, error: str | None = None) -> None:
        """Answer a `host_request` frame with a payload, or with an error."""
        if error is not None:
            self.request("host_response", request_id=request_id, error=error)
        else:
            self.request("host_response", request_id=request_id, payload=payload)

    def abort(self) -> list[dict[str, Any]]:
        """Abort the running turn. Returns dropped queued messages."""
        data = self.request("abort")
        return data["dropped"]

    def get_state(self) -> dict[str, Any]:
        """Return the current agent state."""
        return self.request("get_state")

    def get_messages(self) -> list[dict[str, Any]]:
        """Return the transcript messages."""
        return self.request("get_messages")

    def set_model(self, model: str) -> dict[str, Any]:
        """Switch the active model."""
        return self.request("set_model", model=model)

    def use_profile(
        self, name: str, transcript: str = "continue",
    ) -> dict[str, Any]:
        """Switch to a named profile."""
        return self.request("use_profile", name=name, transcript=transcript)

    def clear_context(self) -> dict[str, Any]:
        """Clear the conversation context."""
        return self.request("clear_context")

    def new_session(self, path: str) -> dict[str, Any]:
        """Start a new session at the given path."""
        return self.request("new_session", path=path)

    def open_session(self, path: str) -> dict[str, Any]:
        """Open an existing session at the given path."""
        return self.request("open_session", path=path)

    def get_diagnostics(self) -> list[dict[str, Any]]:
        """Return the retained diagnostics: startup's and the latest reload's."""
        return self.request("get_diagnostics")["diagnostics"]

    def list_sessions(self, roots_only: bool = True) -> list[dict[str, Any]]:
        """List available sessions."""
        data = self.request("list_sessions", roots_only=roots_only)
        return data["sessions"]

    def close(self) -> int:
        """Close stdin, wait for the process, and return its exit code."""
        if self._closed:
            return self._proc.poll() or 0
        self._closed = True
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        return self._proc.wait(timeout=self._timeout)

    def __enter__(self) -> MidgeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _FrameTooLong(Exception):
    def __init__(self, size: int, limit: int) -> None:
        super().__init__(f"frame of at least {size} bytes exceeds the {limit}-byte limit")
        self.size = size
        self.limit = limit


def _read_frame(out: IO[bytes], limit: int, *, drain: bool = True) -> bytes:
    """One line of at most `limit` bytes, or `_FrameTooLong`.

    `readline()` with no size would buffer a newline-free stream until memory
    runs out, which is exactly what a hostile server would send. With `drain`
    the rest of the line is consumed in bounded reads, so the next call starts
    on a line boundary; without it the caller is giving up on the stream.
    """
    line = out.readline(limit + 1)
    if len(line) <= limit or line.endswith(b"\n"):
        return line
    size = len(line)
    while drain and line and not line.endswith(b"\n"):
        line = out.readline(limit)
        size += len(line)
    raise _FrameTooLong(size, limit)


def _printable(text: str) -> str:
    return "".join(c if c.isprintable() or c == "\t" else f"\\x{ord(c):02x}" for c in text)


def _read_ready(out: IO[bytes], timeout: float, limit: int = MAX_FRAME_BYTES) -> dict[str, Any]:
    """Read the first ready line from the process stdout.

    Uses a separate thread so we can block-read and enforce the timeout.
    Raises ``ProtocolError`` on timeout or a non-ready frame.
    """
    result: list[Any] = []
    exc: list[Exception] = []

    def _do() -> None:
        try:
            line = _read_frame(out, limit, drain=False)
            if line:
                try:
                    result.append(json.loads(line.strip()))
                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    exc.append(ProtocolError(f"first frame is not JSON: {e}"))
        except _FrameTooLong as e:
            exc.append(ProtocolError(str(e)))
        except Exception as e:
            exc.append(e)

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        raise ProtocolError(f"server did not respond within {timeout}s")
    if exc:
        raise exc[0]
    if not result:
        raise ProtocolError("server produced no output")
    frame = result[0]
    if not isinstance(frame, dict) or frame.get("type") != "ready":
        got = frame.get("type") if isinstance(frame, dict) else type(frame).__name__
        raise ProtocolError(f"expected ready frame, got {got!r}")
    return frame
