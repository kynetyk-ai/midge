"""Requests from an extension tool to the RPC host, answered over the protocol.

A tool calls `request(kind, payload)` and awaits the host's answer:

    from midge.host import request

    answer = await request("ask_orchestrator", {"question": question}, timeout=600)

The RPC server binds a `HostChannel` while it serves. The channel is off until
the host declares the kinds it answers with `set_host_requests`; with no
channel bound, or for a kind the host did not declare, `request` raises
`HostUnavailable` at once, so a tool can degrade instead of waiting on a host
that will never answer. See docs/host.md.
"""

from __future__ import annotations

import asyncio
import contextvars
import itertools
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Literal

KIND_PATTERN = re.compile(r"^[a-z][a-z0-9_.]*$")
DEFAULT_TIMEOUT = 600.0

CancelReason = Literal["aborted", "timeout"]
EmitRequest = Callable[[str, str, dict[str, Any], str | None], Awaitable[None]]
EmitCancelled = Callable[[str, CancelReason], Awaitable[None]]

# The id of the tool call being executed, set by `ToolRegistry.invoke`, so a
# request can name the call it belongs to.
current_tool_call_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "midge_current_tool_call_id", default=None
)

_logger = logging.getLogger(__name__)


class HostUnavailable(Exception):
    """No host is connected, or the host does not answer this kind."""


class HostTimeout(Exception):
    """The host did not answer within the timeout."""


class HostRequestError(Exception):
    """The host answered with an error."""


class HostChannel:
    """Pending requests and the kinds the host declared, for one RPC server."""

    def __init__(self, *, emit_request: EmitRequest, emit_cancelled: EmitCancelled) -> None:
        self._emit_request = emit_request
        self._emit_cancelled = emit_cancelled
        self._kinds: frozenset[str] = frozenset()
        self._pending: dict[str, asyncio.Future[Any]] = {}
        self._ids = itertools.count(1)

    @property
    def kinds(self) -> list[str]:
        return sorted(self._kinds)

    def set_kinds(self, kinds: Iterable[str]) -> list[str]:
        """Replace the declared kinds. An empty list turns the channel off."""
        kinds = list(kinds)
        for kind in kinds:
            if not KIND_PATTERN.match(kind):
                raise ValueError(f"invalid request kind: {kind!r}")
        self._kinds = frozenset(kinds)
        _logger.info("host_requests_set kinds=%s", ",".join(self.kinds) or "-")
        return self.kinds

    async def request(self, kind: str, payload: dict[str, Any], timeout: float) -> Any:
        if kind not in self._kinds:
            raise HostUnavailable(f"the host does not answer {kind!r} requests")
        request_id = f"hr-{next(self._ids)}"
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        _logger.info("host_request id=%s kind=%s", request_id, kind)
        try:
            await self._emit_request(request_id, kind, payload, current_tool_call_id.get())
            async with asyncio.timeout(timeout):
                return await future
        except TimeoutError:
            _logger.warning("host_request_timeout id=%s kind=%s", request_id, kind)
            await self._emit_cancelled(request_id, "timeout")
            raise HostTimeout(f"no answer to {kind!r} within {timeout:g}s") from None
        except asyncio.CancelledError:
            _logger.info("host_request_cancelled id=%s kind=%s", request_id, kind)
            await self._emit_cancelled(request_id, "aborted")
            raise
        finally:
            self._pending.pop(request_id, None)

    def resolve(self, request_id: str, *, payload: Any = None, error: str | None = None) -> None:
        """Answer a pending request. `KeyError` if it is not pending."""
        future = self._pending.get(request_id)
        if future is None or future.done():
            raise KeyError(request_id)
        if error is not None:
            future.set_exception(HostRequestError(error))
        else:
            future.set_result(payload)
        _logger.info("host_response id=%s error=%s", request_id, error is not None)


_channel: HostChannel | None = None


def bind(channel: HostChannel | None) -> None:
    """Make `channel` the one `request` uses; `None` unbinds."""
    global _channel
    _channel = channel


def bound() -> HostChannel | None:
    return _channel


async def request(kind: str, payload: dict[str, Any], *, timeout: float = DEFAULT_TIMEOUT) -> Any:
    """Ask the host and return its answer's payload.

    Raises `HostUnavailable` at once when no host is connected or the host has
    not declared `kind`, `HostRequestError` when the host answers with an error,
    and `HostTimeout` after `timeout` seconds.
    """
    if not KIND_PATTERN.match(kind):
        raise ValueError(f"invalid request kind: {kind!r}")
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")
    try:
        json.dumps(payload)
    except (TypeError, ValueError) as e:
        raise TypeError(f"payload is not JSON-serializable: {e}") from e
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    channel = _channel
    if channel is None:
        raise HostUnavailable("no host is connected")
    return await channel.request(kind, payload, timeout)


__all__ = [
    "DEFAULT_TIMEOUT",
    "HostChannel",
    "HostRequestError",
    "HostTimeout",
    "HostUnavailable",
    "bind",
    "bound",
    "current_tool_call_id",
    "request",
]
