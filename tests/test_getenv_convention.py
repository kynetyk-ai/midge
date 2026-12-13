"""Environment reads are confined to the documented places (#215).

Settings never come from the environment outside `config.py`; credentials come
from the environment by name. The permitted reads are:

- `src/midge/config.py` — the resolver, any env name.
- `src/midge/providers/openai_compat.py` — the `OPENAI_API_KEY` fallback only.
- `src/midge/providers/registry.py` — the configured `api_key_env` read only.

Supported read forms: `os.getenv(...)`, `os.environ.get(...)`, `os.environ[...]`
(load only), including via `import os as ...` / `from os import getenv` /
`from os import environ as ...` aliases.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "midge"

CONFIG = SRC / "config.py"
OPENAI_COMPAT = SRC / "providers" / "openai_compat.py"
REGISTRY = SRC / "providers" / "registry.py"


def _module_aliases(tree: ast.AST) -> set[str]:
    """Names bound by `import os as ...` — used as `<alias>.getenv(...)`."""
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "os":
                    aliases.add(a.asname or "os")
    return aliases


def _from_aliases(tree: ast.AST, name: str) -> set[str]:
    """Names bound by `from os import <name> as ...` (absolute imports only)."""
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os" and node.level == 0:
            for a in node.names:
                if a.name == name:
                    aliases.add(a.asname or name)
    return aliases


def _env_reads(tree: ast.AST):
    """Yield (node, key_expr) for each supported environment read.

    `node` is the Call or Subscript node (for line numbers); `key_expr` is the
    expression naming the env var, or None if it could not be isolated.
    """
    module_aliases = _module_aliases(tree)
    getenv_aliases = _from_aliases(tree, "getenv")
    environ_aliases = _from_aliases(tree, "environ")
    for node in ast.walk(tree):
        # os.getenv(...) / getenv(...)
        if isinstance(node, ast.Call):
            func = node.func
            is_getenv = False
            if (isinstance(func, ast.Name) and func.id in getenv_aliases) or (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id in module_aliases
            ):
                is_getenv = True
            if is_getenv:
                key = node.args[0] if len(node.args) == 1 and not node.keywords else None
                yield node, key
                continue
            # os.environ.get(...) / environ.get(...)
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "environ"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id in module_aliases
            ):
                key = node.args[0] if len(node.args) == 1 and not node.keywords else None
                yield node, key
                continue
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Name)
                and func.value.id in environ_aliases
            ):
                key = node.args[0] if len(node.args) == 1 and not node.keywords else None
                yield node, key
                continue
        # os.environ[...] / environ[...] (reads only)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            target = node.value
            is_environ = False
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "environ"
                and isinstance(target.value, ast.Name)
                and target.value.id in module_aliases
            ) or (isinstance(target, ast.Name) and target.id in environ_aliases):
                is_environ = True
            if is_environ:
                yield node, node.slice


def _allowed(path: Path, node: ast.AST, key_expr: ast.AST | None) -> bool:
    if path == CONFIG:
        return True
    if path == OPENAI_COMPAT:
        return (
            isinstance(key_expr, ast.Constant)
            and key_expr.value == "OPENAI_API_KEY"
        )
    if path == REGISTRY:
        # The api_key_env read: key expression must be the documented
        # `config.api_key_env` attribute access, nothing else.
        return (
            isinstance(key_expr, ast.Attribute)
            and key_expr.attr == "api_key_env"
            and isinstance(key_expr.value, ast.Name)
            and key_expr.value.id == "config"
        )
    return False


def _violations(path: Path, code: str) -> list[str]:
    tree = ast.parse(code)
    out = []
    for node, key in _env_reads(tree):
        if not _allowed(path, node, key):
            out.append(f"{node.lineno}: {ast.dump(node)[:60]}")
    return out


# --- Parametrized acceptance/rejection of the supported forms --------------

@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.getenv('OPENAI_API_KEY')",
        "import os\nos.environ.get('OPENAI_API_KEY')",
        "import os\nos.environ['OPENAI_API_KEY']",
        "import os as o\no.getenv('OPENAI_API_KEY')",
        "import os as o\no.environ.get('OPENAI_API_KEY')",
        "import os as o\no.environ['OPENAI_API_KEY']",
        "from os import getenv\ngetenv('OPENAI_API_KEY')",
        "from os import getenv as g\ng('OPENAI_API_KEY')",
        "from os import environ\nenviron.get('OPENAI_API_KEY')",
        "from os import environ\nenviron['OPENAI_API_KEY']",
        "from os import environ as env\nenv.get('OPENAI_API_KEY')",
        "from os import environ as env\nenv['OPENAI_API_KEY']",
    ],
)
def test_openai_compat_accepts_documented_forms(code: str) -> None:
    assert _violations(OPENAI_COMPAT, code) == []


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.getenv('OTHER_KEY')",
        "import os\nos.environ.get('OTHER_KEY')",
        "import os\nos.environ['OTHER_KEY']",
        "import os\nos.environ.get('OPENAI_API_KEY', 'x')",
        "import os\nos.getenv('OPENAI_API_KEY', 'x')",
        "from os import environ\nenviron.get('OPENAI_API_KEY', 'x')",
    ],
)
def test_openai_compat_rejects_other_keys(code: str) -> None:
    assert _violations(OPENAI_COMPAT, code) != []


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.getenv(config.api_key_env)",
        "import os\nos.environ.get(config.api_key_env)",
        "import os\nos.environ[config.api_key_env]",
        "import os as o\no.getenv(config.api_key_env)",
        "import os as o\no.environ.get(config.api_key_env)",
        "import os as o\no.environ[config.api_key_env]",
        "from os import getenv\ngetenv(config.api_key_env)",
        "from os import getenv as g\ng(config.api_key_env)",
        "from os import environ\nenviron.get(config.api_key_env)",
        "from os import environ\nenviron[config.api_key_env]",
        "from os import environ as env\nenv.get(config.api_key_env)",
        "from os import environ as env\nenv[config.api_key_env]",
    ],
)
def test_registry_accepts_config_api_key_env(code: str) -> None:
    assert _violations(REGISTRY, code) == []


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.getenv(other.api_key_env)",
        "import os\nos.environ.get(other.api_key_env)",
        "import os\nos.environ[other.api_key_env]",
        "import os\nos.getenv('OPENAI_API_KEY')",
        "import os\nos.environ.get('OPENAI_API_KEY')",
        "import os\nos.environ['OPENAI_API_KEY']",
        "import os\nos.getenv(config.api_key_env, 'x')",
        "from os import environ\nenviron.get('SETTING')",
    ],
)
def test_registry_rejects_undocumented_forms(code: str) -> None:
    assert _violations(REGISTRY, code) != []


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.environ['SETTING'] = 'x'",
        "import os\ndel os.environ['SETTING']",
        "from os import environ\nenviron['SETTING'] = 'x'",
        "from os import environ as env\ndel env['SETTING']",
    ],
)
def test_environ_stores_and_deletes_are_not_reads(code: str) -> None:
    assert _violations(OPENAI_COMPAT, code) == []
    assert _violations(REGISTRY, code) == []


def test_relative_from_import_is_not_matched() -> None:
    code = "from .os import environ\nenviron.get('OPENAI_API_KEY')"
    assert _violations(OPENAI_COMPAT, code) == []


def test_config_resolver_is_unrestricted() -> None:
    assert _violations(CONFIG, "import os\nos.getenv('anything')\nos.environ.get('x')\nos.environ['y']") == []


# --- Integration scan over src/midge ---------------------------------------

def test_os_getenv_is_confined_to_documented_locations() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node, key in _env_reads(tree):
            if not _allowed(path, node, key):
                rel = path.relative_to(SRC.parent.parent)
                violations.append(f"{rel}:{node.lineno}: env read not permitted here")
    assert not violations, "env reads outside permitted locations:\n" + "\n".join(violations)
