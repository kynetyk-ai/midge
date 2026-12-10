"""What midge declined, dropped or degraded, reported where a client can see it.

A log line is for whoever reads stderr. A client driving midge over RPC needs the
same facts as data: a profile it supplied was dropped, an extension failed to
import, a resumed session fell back to another model. `report` logs exactly as a
warning always did and also records the diagnostic in the active `Diagnostics`,
if one is bound; the RPC server pushes each one as a `diagnostic` frame and
answers `get_diagnostics` with those it retains. The contract, including which
conditions qualify, is `docs/diagnostics.md`.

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

    def to_wire(self) -> dict[str, Any]:
        d = self.diagnostic
        return {
            "event": d.event,
            "severity": d.severity,
            "scope": self.scope,
            "fields": {k: str(v) for k, v in d.fields.items()},
        }


class Diagnostics:
    """Retains startup diagnostics and the latest reload's; notifies subscribers of all."""

    def __init__(self) -> None:
        self.scope: Scope = "startup"
        self._startup: list[Reported] = []
        self._reload: list[Reported] = []
        self._subscribers: list[Callable[[Reported], None]] = []

    def subscribe(self, fn: Callable[[Reported], None]) -> None:
        self._subscribers.append(fn)

    def record(self, diagnostic: Diagnostic) -> None:
        reported = Reported(diagnostic, self.scope)
        if self.scope == "startup":
            self._startup.append(reported)
        elif self.scope == "reload":
            self._reload.append(reported)
        for fn in list(self._subscribers):
            fn(reported)

    def retained(self) -> list[Reported]:
        return [*self._startup, *self._reload]

    def bind(self) -> None:
        """Make this the sink `report` records into, for this context and tasks started from it."""
        _active.set(self)

    @contextmanager
    def bound(self) -> Iterator[None]:
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    @contextmanager
    def reloading(self) -> Iterator[None]:
        self._reload = []
        previous = self.scope
        self.scope = "reload"
        try:
            with self.bound():
                yield
        finally:
            self.scope = previous


_active: ContextVar[Diagnostics | None] = ContextVar("midge_diagnostics", default=None)


def emit(logger: logging.Logger, diagnostic: Diagnostic, *, exc_info: Any = None) -> None:
    fmt = " ".join([diagnostic.event, *(f"{k}=%s" for k in diagnostic.fields)])
    logger.warning(fmt, *diagnostic.fields.values(), exc_info=exc_info)
    sink = _active.get()
    if sink is not None:
        sink.record(diagnostic)


def report(
    logger: logging.Logger,
    event: str,
    *,
    severity: Severity = "warning",
    exc_info: Any = None,
    **fields: Any,
) -> None:
    emit(logger, Diagnostic(event, fields, severity), exc_info=exc_info)


__all__ = ["Diagnostic", "Diagnostics", "Reported", "Scope", "Severity", "emit", "report"]
