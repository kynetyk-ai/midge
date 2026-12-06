"""Asking the person before a project's privileged config keys apply.

`Config.load(trusted=...)` drops the project file's `PRIVILEGED` keys unless the
callback approves that file. Approvals are a JSON object in the trust file
mapping a project config's resolved path to the SHA-256 of the version that was
approved, so any edit to the file asks again. Only the TUI does this: RPC and
headless runs have nobody to ask and apply the project file as written.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.widgets import Static

from midge.config import Config, Diagnostic, UntrustedFile

_EXPLANATION = (
    "Extensions run Python at startup, approve_tools = false stops the TUI asking "
    "before tools run, and a provider or model entry can send your API key to "
    "another server. Until you approve this version of the file, midge ignores them."
)


class TrustApp(App[bool]):
    """Exits with True for `y` and False for anything else that closes it."""

    CSS = """
    Screen { align: center middle; }
    Screen > Vertical {
        width: 80%; height: auto; padding: 1 2;
        background: $panel; border: thick $warning;
    }
    .choices { margin-top: 1; color: $text-muted; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "answer(True)", "Approve"),
        Binding("n", "answer(False)", "Ignore"),
        Binding("escape", "answer(False)", "Ignore", show=False),
        Binding("ctrl+c", "answer(False)", "Ignore", show=False, priority=True),
        Binding("ctrl+d", "answer(False)", "Ignore", show=False, priority=True),
    ]

    def __init__(self, untrusted: UntrustedFile) -> None:
        super().__init__()
        self.untrusted = untrusted

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"{self.untrusted.path} sets:", markup=False)
            yield Static("  " + ", ".join(self.untrusted.keys), markup=False)
            yield Static(_EXPLANATION, markup=False)
            yield Static("[y] approve   [n] ignore them this run", markup=False, classes="choices")

    def action_answer(self, approved: bool) -> None:
        self.exit(approved)


def prompt(untrusted: UntrustedFile) -> bool:
    return bool(TrustApp(untrusted).run())


def load_trusted_config(
    *,
    cwd: Path | None = None,
    home: Path | None = None,
    ask: Callable[[UntrustedFile], bool] | None = None,
) -> tuple[Config, list[Diagnostic], list[str]]:
    """The config with the project's privileged keys applied only if approved,
    its diagnostics, and notices to show on screen.

    The first load refuses the project file, which also keeps a project's
    `trust_file` from choosing the store. The second load checks the store
    again, so a file edited while the prompt was open is still refused.
    """
    config, diagnostics = Config.load(cwd=cwd, home=home, trusted=lambda path, digest: False)
    pending = config.untrusted
    if pending is None:
        return config, diagnostics, []
    store = config.tui.trust_file or (home or Path.home()) / ".midge" / "trusted.json"
    approvals, problems = _read_store(store)
    key = str(pending.path.resolve())
    if approvals.get(key) != pending.digest:
        if not (ask or prompt)(pending):
            return config, diagnostics + problems, [_notice(pending)]
        approvals[key] = pending.digest
        problems += _write_store(store, approvals)
    config, diagnostics = Config.load(
        cwd=cwd,
        home=home,
        trusted=lambda path, digest: approvals.get(str(path.resolve())) == digest,
    )
    notices = [_notice(config.untrusted)] if config.untrusted is not None else []
    return config, diagnostics + problems, notices


def _notice(untrusted: UntrustedFile) -> str:
    return (
        f"Ignored {', '.join(untrusted.keys)} in {untrusted.path}: not approved. "
        "midge asks again next time it starts here."
    )


def _read_store(path: Path) -> tuple[dict[str, str], list[Diagnostic]]:
    if not path.is_file():
        return {}, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return {}, [Diagnostic("config_trust_file_unreadable", {"path": path, "error": e})]
    if not isinstance(data, dict):
        return {}, [Diagnostic("config_trust_file_unreadable", {"path": path, "error": "not an object"})]
    return {k: v for k, v in data.items() if isinstance(v, str)}, []


def _write_store(path: Path, approvals: dict[str, str]) -> list[Diagnostic]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(approvals, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as e:
        return [Diagnostic("config_trust_file_unwritable", {"path": path, "error": e})]
    return []
