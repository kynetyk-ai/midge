"""Asking the person whether to trust a project folder's `.midge/config.toml`.

Trusted folders are a JSON list of resolved paths in the trust file. Until a
folder is trusted its config file is ignored entirely. Only the TUI does this:
RPC and headless runs have nobody to ask and apply the project file as written.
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

from midge.config import Config, Diagnostic, config_paths

_EXPLANATION = (
    "Its .midge/config.toml can load extensions (Python that runs at startup), "
    "turn off tool approval, and send your API key to another server. "
    "Until you trust this folder, midge ignores that file."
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
        Binding("y", "answer(True)", "Trust"),
        Binding("n", "answer(False)", "Ignore"),
        Binding("escape", "answer(False)", "Ignore", show=False),
        Binding("ctrl+c", "answer(False)", "Ignore", show=False, priority=True),
        Binding("ctrl+d", "answer(False)", "Ignore", show=False, priority=True),
    ]

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"Trust {self.folder}?", markup=False)
            yield Static(_EXPLANATION, markup=False)
            yield Static("[y] trust   [n] ignore its config this run", markup=False, classes="choices")

    def action_answer(self, trusted: bool) -> None:
        self.exit(trusted)


def prompt(folder: Path) -> bool:
    return bool(TrustApp(folder).run())


def load_trusted_config(
    *,
    cwd: Path | None = None,
    home: Path | None = None,
    ask: Callable[[Path], bool] | None = None,
) -> tuple[Config, list[Diagnostic], list[str]]:
    """The config, with the project file applied only if its folder is trusted,
    its diagnostics, and notices to show on screen.

    The first load ignores the project file, so the trust file always comes from
    the personal config and a project cannot choose it.
    """
    config, diagnostics = Config.load(cwd=cwd, home=home, trust_project=False)
    if not any(d.event == "config_project_untrusted" for d in diagnostics):
        return config, diagnostics, []
    project = config_paths(cwd=cwd, home=home)[0]
    folder = project.parent.parent.resolve()
    store = config.tui.trust_file or (home or Path.home()) / ".midge" / "trusted.json"
    trusted, problems = _read_store(store)
    if str(folder) not in trusted:
        if not (ask or prompt)(folder):
            notice = f"Ignored {project}: {folder} is not trusted. midge asks again next start."
            return config, diagnostics + problems, [notice]
        problems += _write_store(store, sorted({*trusted, str(folder)}))
    config, diagnostics = Config.load(cwd=cwd, home=home)
    return config, diagnostics + problems, []


def _read_store(path: Path) -> tuple[list[str], list[Diagnostic]]:
    if not path.is_file():
        return [], []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return [], [Diagnostic("config_trust_file_unreadable", {"path": path, "error": e})]
    if not isinstance(data, list):
        return [], [Diagnostic("config_trust_file_unreadable", {"path": path, "error": "not a list"})]
    return [p for p in data if isinstance(p, str)], []


def _write_store(path: Path, folders: list[str]) -> list[Diagnostic]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(folders, indent=2) + "\n", encoding="utf-8")
    except OSError as e:
        return [Diagnostic("config_trust_file_unwritable", {"path": path, "error": e})]
    return []
