from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from midge.agent import Agent
from midge.cli import resume_identity
from midge.client import Client
from midge.commands import Controls
from midge.config import emit
from midge.diagnostics import Diagnostic, Diagnostics, Reported, report
from midge.extensions import load_extensions
from midge.hooks import Context as ContextEvent
from midge.hooks import ContextResult, Hooks
from midge.persistence import Session
from midge.profiles import ProfileSet
from midge.profiles import validate as validate_profiles
from midge.providers import ModelRegistry
from midge.skills import load_skills

_logger = logging.getLogger("midge.test_diagnostics")


@pytest.fixture
def sink() -> Iterator[Diagnostics]:
    diagnostics = Diagnostics()
    with diagnostics.bound():
        yield diagnostics


def _events(sink: Diagnostics) -> list[str]:
    return [r.diagnostic.event for r in sink.retained()]


def test_report_logs_the_same_line_and_records(
    sink: Diagnostics, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        report(_logger, "thing_dropped", severity="error", path=Path("/x/a.py"), count=3)

    assert caplog.records[0].getMessage() == "thing_dropped path=/x/a.py count=3"
    assert caplog.records[0].name == "midge.test_diagnostics"
    assert caplog.records[0].levelno == logging.WARNING
    assert [r.to_wire() for r in sink.retained()] == [
        {
            "event": "thing_dropped",
            "severity": "error",
            "scope": "startup",
            "fields": {"path": "/x/a.py", "count": "3"},
        }
    ]


def test_report_without_a_sink_only_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        report(_logger, "thing_degraded")
    assert caplog.records[0].getMessage() == "thing_degraded"


def test_reload_replaces_the_previous_reload_and_runtime_is_not_retained(
    sink: Diagnostics,
) -> None:
    seen: list[Reported] = []
    sink.subscribe(seen.append)
    report(_logger, "at_startup")
    with sink.reloading():
        report(_logger, "first_reload")
    with sink.reloading():
        report(_logger, "second_reload")
    sink.scope = "runtime"
    report(_logger, "while_running")

    assert _events(sink) == ["at_startup", "second_reload"]
    assert [(r.diagnostic.event, r.scope) for r in seen] == [
        ("at_startup", "startup"),
        ("first_reload", "reload"),
        ("second_reload", "reload"),
        ("while_running", "runtime"),
    ]


def test_reloading_binds_the_sink_it_belongs_to() -> None:
    sink = Diagnostics()
    with sink.reloading():
        report(_logger, "during_reload")
    report(_logger, "after_reload")
    assert _events(sink) == ["during_reload"]


def test_deferred_config_diagnostics_are_reported(sink: Diagnostics) -> None:
    emit([Diagnostic("config_key_unknown", {"key": "nope", "path": "/c.toml"})])
    assert sink.retained()[0].to_wire()["fields"] == {"key": "nope", "path": "/c.toml"}


def test_model_registry_wiring(sink: Diagnostics) -> None:
    registry = ModelRegistry(models={"m": "missing"}, providers={})
    emit(registry.diagnostics)
    reported = sink.retained()[0]
    assert reported.diagnostic.event == "model_provider_undefined"
    assert reported.diagnostic.severity == "error"
    assert reported.to_wire()["fields"]["model"] == "m"


_PROFILE = '''
from midge.profiles import Profile

REVIEWER = Profile(name="reviewer", description="d", prompt="p", tools=("nope",))
'''


def test_dropped_profile_carries_profile_tool_and_path(sink: Diagnostics, tmp_path: Path) -> None:
    path = tmp_path / "reviewer.py"
    path.write_text(_PROFILE)
    hooks = Hooks()
    profiles = ProfileSet()
    registry, _ = load_extensions([tmp_path], hooks=hooks, profiles=profiles)
    emit(validate_profiles(profiles, tools=registry, hook_names=hooks.source_names()))

    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "profile_tool_unknown"
    assert wire["severity"] == "error"
    assert wire["fields"] == {"profile": "reviewer", "tool": "nope", "path": str(path)}


def test_extension_import_failure(sink: Diagnostics, tmp_path: Path) -> None:
    path = tmp_path / "broken.py"
    path.write_text("raise RuntimeError('no')\n")
    load_extensions([tmp_path], hooks=Hooks(), profiles=ProfileSet())
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "extension_import_failed"
    assert wire["fields"] == {"path": str(path), "error": "RuntimeError"}


def test_skill_without_frontmatter(sink: Diagnostics, tmp_path: Path) -> None:
    skill = tmp_path / "deploy" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("no frontmatter\n")
    load_skills([tmp_path])
    wire = sink.retained()[0].to_wire()
    assert (wire["event"], wire["severity"]) == ("skill_frontmatter_missing", "error")
    assert wire["fields"] == {"path": str(skill)}


async def test_failing_hook_handler(sink: Diagnostics) -> None:
    def boom(event: ContextEvent, ctx: object) -> ContextResult:
        raise ValueError("bad")

    hooks = Hooks()
    hooks.on("context", boom, source="/ext/bad.py")
    await hooks.emit(ContextEvent(messages=[]))
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "hook_handler_failed"
    assert wire["fields"] == {"source": "/ext/bad.py", "error": "ValueError"}


def test_resumed_model_overridden(sink: Diagnostics, tmp_path: Path) -> None:
    session = Session.new(tmp_path / "s.jsonl", model="old")
    resume_identity(session, configured="new", configured_explicitly=True)
    session.close()
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "resume_model_overridden"
    assert wire["fields"] == {"recorded": "old", "using": "new"}


def test_truncated_session_line(sink: Diagnostics, tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    Session.new(path, model="m").close()
    with path.open("a") as f:
        f.write('{"type": "mess')
    Session.load(path).close()
    assert _events(sink) == ["session_trailing_line_truncated"]


async def test_fork_without_session_is_a_runtime_diagnostic(tmp_path: Path) -> None:
    path = tmp_path / "p.py"
    path.write_text('from midge.profiles import Profile\nP = Profile(name="p", description="d", prompt="x")\n')
    profiles = ProfileSet()
    load_extensions([tmp_path], hooks=Hooks(), profiles=profiles)
    controls = Controls(Agent(client=Client(), model="m"), profiles=profiles)
    seen: list[Reported] = []
    controls.diagnostics.subscribe(seen.append)

    with controls.diagnostics.bound():
        controls.use_profile("p", transcript="fork")

    assert [(r.diagnostic.event, r.scope) for r in seen] == [
        ("use_profile_fork_without_session", "runtime")
    ]
    assert controls.diagnostics.retained() == []


async def test_controls_reload_collects_under_the_reload_scope(tmp_path: Path) -> None:
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "broken.py").write_text("raise RuntimeError('no')\n")
    skills = tmp_path / "skills"
    (skills / "deploy").mkdir(parents=True)
    (skills / "deploy" / "SKILL.md").write_text("no frontmatter\n")
    controls = Controls(
        Agent(client=Client(), model="m", hooks=Hooks()),
        extension_sources=[ext],
        skill_sources=[skills],
    )

    await controls.reload()

    assert [(r.diagnostic.event, r.scope) for r in controls.diagnostics.retained()] == [
        ("extension_import_failed", "reload"),
        ("skill_frontmatter_missing", "reload"),
    ]

