"""os.getenv is confined to the documented places (#215).

Settings never come from the environment outside `config.py`; credentials come
from the environment by name. The permitted reads are:

- `src/midge/config.py` — the resolver, any env name.
- `src/midge/providers/openai_compat.py` — the `OPENAI_API_KEY` fallback only.
- `src/midge/providers/registry.py` — the configured `api_key_env` read only.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "midge"

CONFIG = SRC / "config.py"
OPENAI_COMPAT = SRC / "providers" / "openai_compat.py"
REGISTRY = SRC / "providers" / "registry.py"


def _os_aliases(tree: ast.AST) -> set[str]:
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "os":
                    aliases.add(a.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for a in node.names:
                if a.name == "getenv":
                    aliases.add(a.asname or "getenv")
    return aliases


def _env_calls(tree: ast.AST):
    aliases = _os_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in aliases:
            yield node
            continue
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr == "getenv" and isinstance(func.value, ast.Name) and func.value.id in aliases:
            yield node
            continue
        if (
            func.attr == "get"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "environ"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id in aliases
        ):
            yield node


def _allowed(path: Path, node: ast.Call) -> bool:
    if path == CONFIG:
        return True
    if path == OPENAI_COMPAT:
        return (
            len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "OPENAI_API_KEY"
        )
    if path == REGISTRY:
        # The api_key_env read: name comes from config, not a literal.
        return not (
            len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        )
    return False


def test_os_getenv_is_confined_to_documented_locations() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in _env_calls(tree):
            if not _allowed(path, node):
                rel = path.relative_to(SRC.parent.parent)
                violations.append(f"{rel}:{node.lineno}: os.getenv/environ read not permitted here")
    assert not violations, "os.getenv outside permitted locations:\n" + "\n".join(violations)
