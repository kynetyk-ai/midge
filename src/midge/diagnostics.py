"""What midge declined, dropped or degraded, reported where a client can see it.

A log line is for whoever reads stderr. A client driving midge over RPC needs the
same facts as data: a profile it supplied was dropped, an extension failed to
import, a resumed session fell back to another model. `report` logs exactly as a
warning always did and also records the diagnostic in the active `Diagnostics`,
if one is bound; the RPC server pushes each one as a `diagnostic` frame and
answers `get_diagnostics` with those that still describe the current state. The
contract, including which conditions qualify, is `docs/diagnostics.md`.

The sink is reached through a context variable rather than threaded through
every loader, for the reason logging is: the condition is noticed deep inside a
loader that has no business knowing who is listening.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Literal

Severity = Literal["warning", "error"]
Scope = Literal["startup", "reload", "runtime"]

# The sub-agent a diagnostic was reported inside, as the envelope its other
# frames carry. Set by the sub-agent runner; `None` for the top-level agent.
current_agent: ContextVar[dict[str, Any] | None] = ContextVar("midge_agent", default=None)


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """`error`: something midge was given is not used at all. `warning`: it is
    used anyway, or replaced by a fallback."""

    event: str
    fields: dict[str, Any] = dataclass_field(default_factory=dict)
    severity: Severity = "warning"


@dataclass(frozen=True, slots=True)
class Reported:
    diagnostic: Diagnostic
    scope: Scope
    agent: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        d = self.diagnostic
        wire: dict[str, Any] = {
            "event": d.event,
            "severity": d.severity,
            "scope": self.scope,
            "fields": dict(d.fields),
        }
        if self.agent is not None:
            wire["agent"] = self.agent
        return wire


class Diagnostics:
    """Retains what describes the current state; notifies subscribers of everything.

    Diagnostics from loading a target (`extensions`, `skills`) are held per
    target, and loading that target again replaces them, so a fixed file stops
    being reported and a reload of one target leaves the other's alone. Other
    startup diagnostics are about inputs nothing re-reads, and stay. Runtime
    ones are delivered and not retained.
    """

    def __init__(self) -> None:
        self.scope: Scope = "startup"
        self._target: str | None = None
        self._retained: dict[str, list[Reported]] = {"": []}
        self._subscribers: list[Callable[[Reported], None]] = []

    def subscribe(self, fn: Callable[[Reported], None]) -> None:
        self._subscribers.append(fn)

    def record(self, diagnostic: Diagnostic) -> None:
        reported = Reported(diagnostic, self.scope, current_agent.get())
        if self._target is not None:
            self._retained.setdefault(self._target, []).append(reported)
        elif self.scope == "startup":
            self._retained[""].append(reported)
        for fn in list(self._subscribers):
            fn(reported)

    def retained(self) -> list[Reported]:
        return [r for group in self._retained.values() for r in group]

    @contextmanager
    def bound(self) -> Iterator[None]:
        """Make this the sink `report` records into, here and in tasks started from here."""
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    @contextmanager
    def loading(self, target: str, *, replace: bool = True) -> Iterator[None]:
        """Collect what loading `target` reports, replacing its previous result unless told not to."""
        if replace:
            self._retained[target] = []
        previous = self._target
        self._target = target
        try:
            with self.bound():
                yield
        finally:
            self._target = previous

    @contextmanager
    def reloading(self) -> Iterator[None]:
        previous = self.scope
        self.scope = "reload"
        try:
            with self.bound():
                yield
        finally:
            self.scope = previous


_active: ContextVar[Diagnostics | None] = ContextVar("midge_diagnostics", default=None)

# `[log] payload_chars`, set by `logs.configure`: an exception's text is
# retained and sent to the client, so it is capped like any other payload.
_message_cap = 0


def set_message_cap(chars: int) -> None:
    global _message_cap
    _message_cap = chars


def failure(e: BaseException) -> dict[str, Any]:
    """The fields that name an exception: its type, and its message on one line, capped."""
    text = " ".join(str(e).split())
    if 0 < _message_cap < len(text):
        text = f"{text[:_message_cap]}… (truncated, {len(text) - _message_cap} chars)"
    return {"error": type(e).__name__, "message": text}


def emit(logger: logging.Logger, diagnostic: Diagnostic, *, exc_info: Any = None) -> None:
    # Strings from here on: a retained exception would keep its traceback alive.
    fields = {k: str(v) for k, v in diagnostic.fields.items()}
    logger.warning(
        " ".join([diagnostic.event, *(f"{k}=%s" for k in fields)]),
        *fields.values(),
        exc_info=exc_info,
    )
    sink = _active.get()
    if sink is not None:
        sink.record(Diagnostic(diagnostic.event, fields, diagnostic.severity))


def report(
    logger: logging.Logger,
    event: str,
    *,
    severity: Severity = "warning",
    exc_info: Any = None,
    **fields: Any,
) -> None:
    emit(logger, Diagnostic(event, fields, severity), exc_info=exc_info)


__all__ = [
    "Diagnostic",
    "Diagnostics",
    "Reported",
    "Scope",
    "Severity",
    "current_agent",
    "emit",
    "failure",
    "report",
    "set_message_cap",
]
