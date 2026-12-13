from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import tempfile

from midge.logs import payload
from midge.tools import tool

_logger = logging.getLogger(__name__)

_MAX_LINES = 2000
_MAX_BYTES = 50_000
_DEFAULT_TIMEOUT = 60
_KILL_GRACE_S = 2.0
_POLL_S = 0.05


@tool
async def bash(command: str, timeout: int | None = None) -> str:
    """Run a shell command via /bin/bash -c. Stdout and stderr are interleaved.
    Output is tail-truncated at 2000 lines / 50KB; full output spills to a temp file.

    Args:
        command: shell command string
        timeout: max seconds to wait (default 60)
    """
    timeout_s = timeout if timeout is not None else _DEFAULT_TIMEOUT
    _logger.debug("bash_exec timeout=%d command=%s", timeout_s, payload(command))
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash",
        "-c",
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )

    try:
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        _logger.warning("bash_timeout pid=%d timeout=%d", proc.pid, timeout_s)
        observed_cancel = await _cleanup_cancellation_resistant(proc)
        if observed_cancel is not None:
            raise observed_cancel from None
        raise TimeoutError(f"Command timed out after {timeout_s}s") from None
    except asyncio.CancelledError:
        _logger.info("bash_cancelled pid=%d", proc.pid)
        await _cleanup_cancellation_resistant(proc)
        raise

    output = stdout_b.decode("utf-8", errors="replace")
    return _format_output(output, proc.returncode or 0)


async def _cleanup_cancellation_resistant(
    proc: asyncio.subprocess.Process,
) -> asyncio.CancelledError | None:
    """Run _terminate shielded. Returns an observed CancelledError if cancellation
    arrived while cleanup was in flight; otherwise None."""
    cleanup = asyncio.ensure_future(_terminate(proc))
    observed: asyncio.CancelledError | None = None
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError as exc:
            observed = observed or exc
            continue
    if cleanup.cancelled():
        return observed
    if observed is not None:
        return observed
    return None


def _kill_group(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, sig)


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """Bounded: SIGTERM, grace (waiting for group disappearance), SIGKILL, grace.

    The leader may exit on SIGTERM while a same-group descendant (which may
    ignore it) outlives it, so we wait for the process group to disappear up to
    the grace deadline, reaping the leader in the meantime.
    """
    _kill_group(proc.pid, signal.SIGTERM)
    await _wait_group_gone(proc, _KILL_GRACE_S)
    if _group_alive(proc.pid):
        _logger.warning("bash_sigkill_escalated pid=%d grace=%.1f", proc.pid, _KILL_GRACE_S)
        _kill_group(proc.pid, signal.SIGKILL)
        await _wait_group_gone(proc, _KILL_GRACE_S)
    if _group_alive(proc.pid):
        # Leader may already be reaped; the group can still exist as a zombie
        # or reparented straggler. State only what we know.
        if proc.returncode is not None:
            _logger.error("bash_group_present pid=%d leader_reaped=True", proc.pid)
        else:
            _logger.error("bash_unkillable pid=%d", proc.pid)


async def _wait_group_gone(proc: asyncio.subprocess.Process, grace_s: float) -> None:
    """Wait until the process group is gone or the deadline passes.

    A dead leader must not skip the remaining grace while a same-group
    descendant can still finish. `proc.returncode` is set by asyncio's
    subprocess watcher after it reaps the leader.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    while True:
        if not _group_alive(proc.pid):
            # Give the watcher a moment to set returncode.
            remaining = deadline - loop.time()
            if remaining > 0 and proc.returncode is None:
                try:
                    await asyncio.sleep(min(remaining, _POLL_S))
                except asyncio.CancelledError:
                    raise
            return
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, _POLL_S))


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _format_output(output: str, returncode: int) -> str:
    spill_path: str | None = None
    if len(output.encode("utf-8")) > _MAX_BYTES:
        fd, spill_path = tempfile.mkstemp(prefix="midge_bash_", suffix=".log")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(output)
        # The model is told the path; the operator otherwise never learns a
        # temp file was created, and nothing ever removes it.
        _logger.warning(
            "bash_output_spilled path=%s bytes=%d", spill_path, len(output.encode("utf-8"))
        )

    lines = output.splitlines()
    truncated = False
    if len(lines) > _MAX_LINES:
        lines = lines[-_MAX_LINES:]
        truncated = True

    body = "\n".join(lines)
    while len(body.encode("utf-8")) > _MAX_BYTES and lines:
        lines.pop(0)
        truncated = True
        body = "\n".join(lines)

    parts: list[str] = []
    if spill_path is not None:
        parts.append(f"[full output spilled to {spill_path}]")
    if truncated:
        parts.append(f"[output truncated; showing last {len(lines)} lines]")
    if parts:
        body = "\n".join(parts) + "\n" + body
    if truncated:
        _logger.warning("bash_output_truncated kept_lines=%d", len(lines))
    if returncode != 0:
        body += f"\n[exit code: {returncode}]"
    return body
