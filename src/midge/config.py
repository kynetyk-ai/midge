"""Central configuration. Only entrypoints construct a `Config`.

midge is configured by a TOML file, overridden by environment variables,
overridden by command-line flags:

    flag > env > config > default

A `Config` is built by the entrypoint and passed inward. Library modules take
parameters; they never read the environment and there is deliberately **no
module-level `get_config()`**. A global would let any module reach configuration
— which is the coupling this module exists to remove — and would be untestable
without monkeypatching. It is the same rule `logs.configure` already states for
handlers, applied to the rest of configuration.

The one value that stays in the environment is `OPENAI_API_KEY`. A credential
does not belong in a file that gets committed, so it is not a field here and
`config_key_unknown` is reported if someone puts it in the file anyway.

`load` parses and returns diagnostics rather than logging them, because it has to
run *before* `logs.configure` — the log level is one of the things it resolves.
Entrypoints call `emit` once logging is up. A malformed file is a diagnostic and
never an exception: a typo should not stop the harness from starting, but it also
should not silently run on settings nobody asked for.

Discovery, project before user, merged per key:

    ./.midge/config.toml
    ~/.midge/config.toml
"""

from __future__ import annotations

import hashlib
import logging
import os
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_PAYLOAD_CHARS = 2000
DEFAULT_KEEP_RECENT = 20_000
DEFAULT_REPEAT_LIMIT = 5
DEFAULT_SYSTEM_SKILL_DIR = Path("/usr/share/midge-kit/skills")

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")

# Marks a section whose sub-table names are user data rather than a fixed set.
_OPEN = "*"


# --- diagnostics ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A parse problem, held until there is somewhere to log it."""

    event: str
    fields: dict[str, Any] = dataclass_field(default_factory=dict)


def emit(diagnostics: Iterable[Diagnostic]) -> None:
    """Log deferred parse diagnostics. Call after `logs.configure`."""
    for d in diagnostics:
        _logger.warning("%s %s", d.event, " ".join(f"{k}={v}" for k, v in d.fields.items()))


# --- the shape -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LogConfig:
    level: str = "WARNING"
    openai_level: str = "WARNING"
    file: Path | None = None
    payload_chars: int = DEFAULT_PAYLOAD_CHARS


@dataclass(frozen=True, slots=True)
class RetryConfig:
    max_attempts: int = 3
    base_delay: float = 0.5
    # A ceiling on any single wait, including one the server asked for. Without
    # it a `Retry-After: 3600` would park a turn for an hour.
    max_delay: float = 60.0


@dataclass(frozen=True, slots=True)
class SubagentConfig:
    """What an operator owns about sub-agents. Prompt, tools and model are
    declared per agent in the `.py` file."""

    max_concurrent: int = 4
    # The budget an agent that declares no `timeout` of its own gets.
    timeout: float = 300.0
    # A ceiling, not a default: an author sets the budget and a caller may ask
    # for more, but nothing gets past this.
    max_timeout: float = 900.0


@dataclass(frozen=True, slots=True)
class ExtensionConfig:
    """Whether to load extensions nobody named on the command line.

    Same shape as `SessionConfig`, and off by default where that is on. The
    asymmetry is the risk: a session writes a file, an extension is arbitrary
    Python imported into this process before the first prompt. Turning this on
    says "run whatever is in that directory", so it is a thing you do rather
    than a thing that happens to you.

    `--extension-dir` is unaffected — naming a directory is a deliberate
    request, the same rule `resolve_session_path` states for `--session`.
    """

    enabled: bool = False
    # None means `cwd/.agents/extensions`, resolved where it is used. `.agents/`
    # rather than `.midge/` because an extension is source you would commit,
    # and `.midge/` is runtime state this repo gitignores.
    dir: Path | None = None


@dataclass(frozen=True, slots=True)
class SkillsConfig:
    # Searched after every project and user skill directory, so a skill there
    # is shadowed by any other skill with the same name.
    system_dir: Path = DEFAULT_SYSTEM_SKILL_DIR


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """What the agent is when no profile says otherwise.

    `system_prompt` is the base prompt for a *new* session. A resumed one keeps
    the prompt it recorded, and a profile replaces both — so this is the
    domain's default identity, the thing that stops every agent without a
    profile from introducing itself as a coding assistant. Already resolved:
    `[agent] system_prompt_file`, when set, has been read into it.
    """

    system_prompt: str | None = None
    # Consecutive identical tool calls with identical results before the model
    # is told it is repeating itself. 0 turns the guard off.
    repeat_limit: int = DEFAULT_REPEAT_LIMIT


@dataclass(frozen=True, slots=True)
class ToolsConfig:
    """Which of midge's built-in coding tools load.

    `True` loads all of them, `False` none, and a tuple only those named — a
    notes domain might keep `read` for skills and drop `bash`. Extension tools
    are unaffected either way. Names are checked against the built-ins where
    they are loaded, not here, because only the loader knows what exists.
    """

    builtin: bool | tuple[str, ...] = True


@dataclass(frozen=True, slots=True)
class TuiConfig:
    """What only the interactive front-end does.

    `approve_tools` asks before any tool that is not read-only runs. On by
    default because a person is watching, which is the one situation where
    asking is possible. RPC never asks — an unattended caller has nobody to ask,
    and a prompt that nobody answers is a hang, not a safeguard.
    """

    approve_tools: bool = True
    # Where approvals of project config files are recorded. None means
    # `~/.midge/trusted.json`, resolved where it is used.
    trust_file: Path | None = None


@dataclass(frozen=True, slots=True)
class UntrustedFile:
    """A project config whose privileged keys were ignored, and the SHA-256 of
    the bytes that were parsed, so an approval names exactly that version."""

    path: Path
    digest: str
    keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionConfig:
    enabled: bool = True
    # None means `cwd/.midge/sessions`, resolved where it is used rather than
    # here. `Path.cwd()` evaluated at import time freezes whatever directory the
    # interpreter started in — the reason `config_paths` is a function too.
    dir: Path | None = None


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """How to reach one service — an entry in `[providers.*]`.

    Separate from `[models.*]`, which says which service a model lives on. Two
    tables because they answer different questions, and a service is named once
    however many models sit on it.
    """

    kind: str = "openai"
    base_url: str | None = None
    # The *name* of the variable holding the credential, never the credential.
    # A config file gets committed; see the module docstring.
    api_key_env: str | None = None
    include_usage: bool | None = None


@dataclass(frozen=True, slots=True)
class ModelOptions:
    """Request settings for one model, from its `[models.*]` entry.

    Passed to the vendor unchecked, like the model id: the accepted values
    differ by vendor and change over time.
    """

    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class Config:
    model: str = DEFAULT_MODEL
    # Where `model` came from — `MIDGE_MODEL`, `model`, or `""` when nobody set
    # it. Not a setting; the one piece of provenance anything needs, because a
    # resumed session's recorded model must beat a default and lose to a model
    # the operator actually asked for this run.
    model_source: str = ""
    # None means "infer": no base_url is OpenAI, a base_url is something
    # OpenAI-compatible. `providers.resolve` owns that heuristic.
    provider: str | None = None
    base_url: str | None = None
    # None means "whatever the provider declares"; True/False overrides it.
    include_usage: bool | None = None
    # The profile to start under, by name. Discovery supplies the set; this
    # names one of them. `--profile` outranks it.
    default_profile: str | None = None
    # What `use_profile(..., resume_last)` does when the named profile has no
    # prior transcript in this session. `fork` because a caller reaching for
    # `resume_last` is working thread-per-profile, and `fork` is that model's
    # first-run behaviour — `continue` would merge two threads the option exists
    # to keep apart.
    resume_fallback: str = "fork"
    compaction_threshold: int | None = None
    compaction_keep_recent: int = DEFAULT_KEEP_RECENT
    log: LogConfig = LogConfig()
    retry: RetryConfig = RetryConfig()
    extensions: ExtensionConfig = ExtensionConfig()
    session: SessionConfig = SessionConfig()
    skills: SkillsConfig = SkillsConfig()
    tui: TuiConfig = TuiConfig()
    agent: AgentConfig = AgentConfig()
    tools: ToolsConfig = ToolsConfig()
    subagents: SubagentConfig = SubagentConfig()
    # The model registry. Empty is permissive — any model string is accepted and
    # goes to the single provider above, which is every install that predates
    # these tables. Writing a `[models]` table is what turns enforcement on.
    providers: Mapping[str, ProviderConfig] = dataclass_field(default_factory=dict)
    models: Mapping[str, str] = dataclass_field(default_factory=dict)
    # Only for models in `models`; a model with no options is absent.
    model_options: Mapping[str, ModelOptions] = dataclass_field(default_factory=dict)
    # Set when `trusted` refused the project file. Not a setting.
    untrusted: UntrustedFile | None = None

    @classmethod
    def load(
        cls,
        *,
        cwd: Path | None = None,
        home: Path | None = None,
        trusted: Callable[[Path, str], bool] | None = None,
    ) -> tuple[Config, list[Diagnostic]]:
        """`trusted(path, digest)` decides whether the project file's
        `PRIVILEGED` keys apply. None applies them, which is what RPC and
        headless runs do."""
        project, user = config_paths(cwd=cwd, home=home)
        diagnostics: list[Diagnostic] = []
        merged, digest = _read(project, diagnostics)
        untrusted = None
        keys = _privileged(merged)
        if trusted is not None and keys and not trusted(project, digest):
            untrusted = UntrustedFile(project, digest, keys)
            merged = _without(merged, keys)
            diagnostics.append(
                Diagnostic("config_project_untrusted", {"path": project, "ignored": ",".join(keys)})
            )
        _fold(merged, _read(user, diagnostics)[0])
        src = _Source(merged, diagnostics)
        models, model_options = _models(src)
        config = cls(
            model=src.text(None, "model", "MIDGE_MODEL", default=DEFAULT_MODEL),
            model_source=src.origin(None, "model", "MIDGE_MODEL"),
            provider=src.text("provider", "name", "MIDGE_PROVIDER"),
            base_url=src.text("provider", "base_url", "OPENAI_BASE_URL"),
            include_usage=src.flag("provider", "include_usage", "MIDGE_INCLUDE_USAGE"),
            default_profile=src.text("profiles", "default", "MIDGE_PROFILE"),
            resume_fallback=src.choice(
                "profiles", "resume_fallback", ("fork", "continue"), default="fork"
            ),
            compaction_threshold=src.integer("compaction", "threshold"),
            compaction_keep_recent=src.integer(
                "compaction", "keep_recent", default=DEFAULT_KEEP_RECENT
            ),
            log=LogConfig(
                level=src.text("log", "level", "MIDGE_LOG_LEVEL", default="WARNING"),
                openai_level=src.text(
                    "log", "openai_level", "MIDGE_LOG_LEVEL_OPENAI", default="WARNING"
                ),
                file=src.path("log", "file", "MIDGE_LOG_FILE"),
                payload_chars=src.integer(
                    "log",
                    "payload_chars",
                    "MIDGE_LOG_PAYLOAD_CHARS",
                    default=DEFAULT_PAYLOAD_CHARS,
                ),
            ),
            retry=RetryConfig(
                max_attempts=src.integer("retry", "max_attempts", default=3),
                base_delay=src.number("retry", "base_delay", default=0.5),
                max_delay=src.number("retry", "max_delay", default=60.0),
            ),
            subagents=SubagentConfig(
                max_concurrent=src.integer("subagents", "max_concurrent", default=4),
                timeout=src.number("subagents", "timeout", default=300.0),
                max_timeout=src.number("subagents", "max_timeout", default=900.0),
            ),
            extensions=ExtensionConfig(
                enabled=src.flag("extensions", "enabled", "MIDGE_EXTENSIONS", default=False),
                dir=src.path("extensions", "dir", "MIDGE_EXTENSION_DIR"),
            ),
            session=SessionConfig(
                enabled=src.flag("session", "enabled", "MIDGE_SESSION", default=True),
                dir=src.path("session", "dir", "MIDGE_SESSION_DIR"),
            ),
            skills=SkillsConfig(
                system_dir=src.path(
                    "skills",
                    "system_dir",
                    "MIDGE_SYSTEM_SKILL_DIR",
                    default=DEFAULT_SYSTEM_SKILL_DIR,
                ),
            ),
            agent=AgentConfig(
                system_prompt=_system_prompt(src),
                repeat_limit=src.integer("agent", "repeat_limit", default=DEFAULT_REPEAT_LIMIT),
            ),
            tools=ToolsConfig(builtin=src.names("tools", "builtin", "MIDGE_BUILTIN_TOOLS")),
            tui=TuiConfig(
                approve_tools=src.flag(
                    "tui", "approve_tools", "MIDGE_APPROVE_TOOLS", default=True
                ),
                trust_file=src.path("tui", "trust_file"),
            ),
            providers=_providers(src),
            models=models,
            model_options=model_options,
            untrusted=untrusted,
        )
        diagnostics.extend(src.unrecognized())
        if config.providers and (config.provider or config.base_url):
            # Two ways to say the same thing. `[providers.*]` is the general
            # form, so it wins and the singular is reported rather than silently
            # merged — a base_url that looks configured but is not would be
            # worse than being told.
            diagnostics.append(
                Diagnostic("config_provider_singular_ignored", {"in_favour_of": "providers"})
            )
        return config, diagnostics


def _system_prompt(src: _Source) -> str | None:
    """`[agent] system_prompt`, or the contents of `system_prompt_file`.

    A file because a real identity prompt is paragraphs, and TOML makes
    multi-line strings easy to get subtly wrong. Both set is ambiguous: the
    file wins, since it is the more deliberate of the two, and it is reported.
    An unreadable file degrades to no prompt configured — the default identity
    — with a diagnostic, never a failure to start.
    """
    inline = src.text("agent", "system_prompt", "MIDGE_SYSTEM_PROMPT")
    path = src.path("agent", "system_prompt_file")
    if path is None:
        return inline
    if inline is not None:
        src.report("config_agent_prompt_both", {"using": "system_prompt_file"})
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError as e:
        src.report("config_agent_prompt_file_unreadable", {"path": str(path), "error": str(e)})
        return None


def config_paths(*, cwd: Path | None = None, home: Path | None = None) -> list[Path]:
    """Project config before personal, most specific first.

    A function rather than a module constant, for the reason `default_skill_dirs`
    gives: `Path.cwd()` resolved at import time freezes whatever directory the
    interpreter started in.
    """
    return [
        (cwd or Path.cwd()) / ".midge" / "config.toml",
        (home or Path.home()) / ".midge" / "config.toml",
    ]


_PROVIDER_KEYS = ("kind", "base_url", "api_key_env", "include_usage")


def _providers(src: _Source) -> dict[str, ProviderConfig]:
    out: dict[str, ProviderConfig] = {}
    for name, table in src.tables("providers", keys=_PROVIDER_KEYS).items():
        out[name] = ProviderConfig(
            kind=_as(src, f"providers.{name}.kind", table.get("kind"), str) or "openai",
            base_url=_as(src, f"providers.{name}.base_url", table.get("base_url"), str),
            api_key_env=_as(src, f"providers.{name}.api_key_env", table.get("api_key_env"), str),
            include_usage=_as(
                src, f"providers.{name}.include_usage", table.get("include_usage"), bool
            ),
        )
    return out


def _models(src: _Source) -> tuple[dict[str, str], dict[str, ModelOptions]]:
    """Model id -> provider name, and model id -> its options.

    A model with no provider is not a model entry, so its options go with it.
    One pass because `tables` reports unknown keys on every call.
    """
    models: dict[str, str] = {}
    options: dict[str, ModelOptions] = {}
    for name, table in src.tables("models", keys=("provider", "reasoning_effort")).items():
        raw = table.get("provider")
        provider = _as(src, f"models.{name}.provider", raw, str)
        if provider:
            models[name] = provider
            effort = _as(
                src, f"models.{name}.reasoning_effort", table.get("reasoning_effort"), str
            )
            if effort:
                options[name] = ModelOptions(reasoning_effort=effort)
        elif raw is None:
            # Only when it is genuinely absent — a wrong type already reported.
            src.report("config_model_provider_missing", {"model": name})
    return models, options


def _as(src: _Source, key: str, raw: Any, want: type) -> Any:
    """A TOML value of exactly the expected type, or None with a diagnostic.

    Narrower than `_Source`'s accessors on purpose: these come only from the
    file, never from the environment, so there is no string to coerce — a wrong
    type is a mistake rather than a spelling. Exact type rather than `isinstance`
    because `bool` is a subclass of `int`, and `kind = true` should be reported,
    not read as `1`.
    """
    if raw is None or type(raw) is want:
        return raw
    src.report("config_value_invalid", {"key": key, "want": want.__name__, "got": repr(raw)})
    return None


# --- reading and merging ---------------------------------------------------

# Keys a project file can use to run code, stop the TUI asking before tools run,
# or send a credential to another server. `trust_file` is here so a project
# cannot point the approval store at a file it wrote.
PRIVILEGED = (
    "extensions",
    "provider",
    "providers",
    "models",
    "tui.approve_tools",
    "tui.trust_file",
)


def _privileged(data: dict[str, Any]) -> tuple[str, ...]:
    def present(key: str) -> bool:
        section, _, inner = key.partition(".")
        table = data.get(section)
        return section in data if not inner else isinstance(table, dict) and inner in table

    return tuple(k for k in PRIVILEGED if present(k))


def _without(data: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in data.items()}
    for key in keys:
        section, _, inner = key.partition(".")
        if inner:
            out[section].pop(inner)
        else:
            out.pop(section)
    return out


def _read(path: Path, diagnostics: list[Diagnostic]) -> tuple[dict[str, Any], str]:
    """The parsed file and the SHA-256 of its bytes; empty for a missing or
    unreadable file."""
    if not path.is_file():
        return {}, ""
    try:
        raw = path.read_bytes()
        return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        diagnostics.append(
            Diagnostic(
                "config_file_unreadable",
                {"path": path, "error": f"{type(e).__name__}: {e}"},
            )
        )
        return {}, ""


def _fold(into: dict[str, Any], data: dict[str, Any]) -> None:
    """Merge per key, earliest source winning.

    Per key rather than whole-file, so a project file that sets `model` does not
    silently discard the user file's `[log] level`. Same shape as the skills
    loader, where each *name* is claimed independently.
    """
    for key, value in data.items():
        if isinstance(value, dict):
            table = into.setdefault(key, {})
            if isinstance(table, dict):
                for inner, v in value.items():
                    table.setdefault(inner, v)
        else:
            into.setdefault(key, value)


class _Source:
    """One merged document plus the environment, resolving in precedence order.

    Precedence lives here once so it cannot be got wrong field by field, and
    every key that is asked for is recorded — which is what makes reporting the
    keys nobody asked for possible.
    """

    def __init__(self, data: dict[str, Any], diagnostics: list[Diagnostic]) -> None:
        self._data = data
        self._diagnostics = diagnostics
        self._asked: set[tuple[str | None, str]] = set()

    def text(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = None
    ) -> Any:
        raw, _ = self._raw(section, key, env)
        if raw is None:
            return default
        if isinstance(raw, str):
            return raw
        return self._bad(section, key, raw, "string", default)

    def integer(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = None
    ) -> Any:
        raw, _ = self._raw(section, key, env)
        if raw is None:
            return default
        # bool is an int in Python; accepting `true` as 1 would be a silent
        # misreading of an obvious mistake.
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        try:
            return int(str(raw).strip())
        except ValueError:
            return self._bad(section, key, raw, "integer", default)

    def number(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = None
    ) -> Any:
        raw, _ = self._raw(section, key, env)
        if raw is None:
            return default
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        try:
            return float(str(raw).strip())
        except ValueError:
            return self._bad(section, key, raw, "number", default)

    def flag(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = None
    ) -> Any:
        raw, _ = self._raw(section, key, env)
        if raw is None:
            return default
        if isinstance(raw, bool):
            return raw
        lowered = str(raw).strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        return self._bad(section, key, raw, "boolean", default)

    def names(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = True
    ) -> bool | tuple[str, ...]:
        """All, none, or a list: `true`, `false`, or `["read", "ls"]`.

        From the environment the list is comma-separated, since a variable has
        no arrays: `MIDGE_BUILTIN_TOOLS=read,ls`.
        """
        raw, _ = self._raw(section, key, env)
        if raw is None:
            return default
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            return tuple(n.strip() for n in raw.split(",") if n.strip())
        if isinstance(raw, list) and all(isinstance(n, str) for n in raw):
            return tuple(raw)
        return self._bad(section, key, raw, "boolean or list of names", default)

    def path(
        self, section: str | None, key: str, env: str | None = None, *, default: Any = None
    ) -> Any:
        raw = self.text(section, key, env)
        if raw is None:
            return default
        return Path(raw).expanduser()

    def tables(self, section: str, *, keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        """A section whose sub-table *names* belong to the user — `[providers.foo]`.

        Their names are data, so they cannot be checked against a list of known
        keys the way every other section is. What can be checked, and is, are the
        keys inside each one.
        """
        self._asked.add((section, _OPEN))
        raw = self._data.get(section)
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for name, table in raw.items():
            if not isinstance(table, dict):
                self.report(
                    "config_value_invalid",
                    {"key": f"{section}.{name}", "want": "table", "got": repr(table)},
                )
                continue
            for key in table:
                if key not in keys:
                    self.report("config_key_unknown", {"key": f"{section}.{name}.{key}"})
            out[name] = table
        return out

    def report(self, event: str, fields: dict[str, Any]) -> None:
        self._diagnostics.append(Diagnostic(event, fields))

    def unrecognized(self) -> list[Diagnostic]:
        """Keys and sections present in the file that no field asked for.

        A typo in a key name would otherwise be indistinguishable from a setting
        that has no effect — and `api_key` in the file has to be visibly ignored
        rather than quietly.
        """
        known = {s for s, _ in self._asked if s is not None}
        out: list[Diagnostic] = []
        for key, value in self._data.items():
            if isinstance(value, dict):
                if key not in known:
                    out.append(Diagnostic("config_section_unknown", {"section": key}))
                    continue
                if (key, _OPEN) in self._asked:
                    continue  # `tables()` already checked what it could
                out.extend(
                    Diagnostic("config_key_unknown", {"key": f"{key}.{inner}"})
                    for inner in value
                    if (key, inner) not in self._asked
                )
            elif (None, key) not in self._asked:
                out.append(Diagnostic("config_key_unknown", {"key": key}))
        return out

    def _raw(self, section: str | None, key: str, env: str | None) -> tuple[Any, str]:
        self._asked.add((section, key))
        if env is not None:
            from_env = os.getenv(env)
            if from_env is not None:
                return from_env, env
        table = self._data if section is None else self._data.get(section)
        if isinstance(table, dict) and key in table:
            return table[key], key if section is None else f"{section}.{key}"
        return None, ""

    def choice(
        self, section: str | None, key: str, allowed: tuple[str, ...], *, default: str
    ) -> str:
        """A string from a fixed set. Anything else degrades to `default` and
        says so, the rule everywhere else here: a typo must not stop the harness
        from starting, and must not silently change what it does either."""
        raw = self.text(section, key)
        if raw is None:
            return default
        if raw in allowed:
            return raw
        return self._bad(section, key, raw, " | ".join(allowed), default)

    def origin(self, section: str | None, key: str, env: str | None = None) -> str:
        """Where a value came from, or `""` if nothing set it and the default is
        in play. `_raw` has always computed this and every accessor discarded
        it; the difference between "the operator asked for this" and "nobody
        said anything" is what lets a stored prior choice — a session's recorded
        model — take part in precedence rather than sit above it."""
        _value, where = self._raw(section, key, env)
        return where

    def _bad(self, section: str | None, key: str, raw: Any, want: str, default: Any) -> Any:
        self._diagnostics.append(
            Diagnostic(
                "config_value_invalid",
                {
                    "key": key if section is None else f"{section}.{key}",
                    "want": want,
                    "got": repr(raw),
                    "using": repr(default),
                },
            )
        )
        return default


__all__ = [
    "DEFAULT_KEEP_RECENT",
    "DEFAULT_MODEL",
    "DEFAULT_PAYLOAD_CHARS",
    "DEFAULT_REPEAT_LIMIT",
    "DEFAULT_SYSTEM_SKILL_DIR",
    "PRIVILEGED",
    "Config",
    "Diagnostic",
    "ExtensionConfig",
    "LogConfig",
    "ProviderConfig",
    "RetryConfig",
    "SkillsConfig",
    "UntrustedFile",
    "config_paths",
    "emit",
]
