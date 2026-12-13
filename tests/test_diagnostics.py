from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from midge.agent import Agent
from midge.cli import resume_identity
from midge.client import Client
from midge.commands import Controls
from midge.config import emit
from midge.diagnostics import (
    Diagnostic,
    Diagnostics,
    Reported,
    current_agent,
    failure,
    report,
    set_message_cap,
)
from midge.extensions import load_extensions
from midge.hooks import Context as ContextEvent
from midge.hooks import ContextResult, Hooks
from midge.persistence import Session, list_sessions
from midge.profiles import ProfileSet
from midge.profiles import validate as validate_profiles
from midge.providers import ModelRegistry
from midge.skills import load_skills

_logger = logging.getLogger("midge.test_diagnostics")
SRC = Path(__file__).resolve().parent.parent / "src" / "midge"


@pytest.fixture
def sink() -> Iterator[Diagnostics]:
    diagnostics = Diagnostics()
    with diagnostics.bound():
        yield diagnostics


def _events(sink: Diagnostics) -> list[str]:
    return [r.diagnostic.event for r in sink.retained()]


# --- the reporter ---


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


def test_fields_are_retained_as_strings(sink: Diagnostics) -> None:
    report(_logger, "thing_failed", error=ValueError("bad"))
    assert sink.retained()[0].diagnostic.fields == {"error": "bad"}


def test_a_diagnostic_inside_a_sub_agent_carries_its_envelope(sink: Diagnostics) -> None:
    envelope = {"agent": "explore", "agent_id": "c1", "parent_id": None, "depth": 1}
    seen: list[Reported] = []
    sink.subscribe(seen.append)
    token = current_agent.set(envelope)
    try:
        report(_logger, "hook_handler_failed")
    finally:
        current_agent.reset(token)
    report(_logger, "at_top_level")

    assert seen[0].to_wire()["agent"] == envelope
    assert "agent" not in seen[1].to_wire()


# --- what is retained ---


def test_loading_a_target_again_replaces_its_previous_result(sink: Diagnostics) -> None:
    report(_logger, "config_key_unknown")
    with sink.loading("extensions"):
        report(_logger, "profile_tool_unknown")
    with sink.loading("skills"):
        report(_logger, "skill_frontmatter_missing")
    with sink.reloading(), sink.loading("extensions"):
        report(_logger, "extension_import_failed")

    assert [(r.diagnostic.event, r.scope) for r in sink.retained()] == [
        ("config_key_unknown", "startup"),
        ("extension_import_failed", "reload"),
        ("skill_frontmatter_missing", "startup"),
    ]


def test_loading_without_replace_adds_to_the_target(sink: Diagnostics) -> None:
    with sink.loading("extensions"):
        report(_logger, "tool_name_shadowed")
    with sink.loading("extensions", replace=False):
        report(_logger, "profile_tool_unknown")
    assert _events(sink) == ["tool_name_shadowed", "profile_tool_unknown"]


def test_runtime_is_delivered_and_not_retained(sink: Diagnostics) -> None:
    seen: list[Reported] = []
    sink.subscribe(seen.append)
    sink.scope = "runtime"
    report(_logger, "while_running")
    assert sink.retained() == []
    assert [(r.diagnostic.event, r.scope) for r in seen] == [("while_running", "runtime")]


def test_loading_binds_the_sink_it_belongs_to() -> None:
    sink = Diagnostics()
    with sink.loading("skills"):
        report(_logger, "during_load")
    report(_logger, "after_load")
    assert _events(sink) == ["during_load"]


# --- the converted sources ---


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


def test_extension_import_failure_carries_the_message(sink: Diagnostics, tmp_path: Path) -> None:
    path = tmp_path / "broken.py"
    path.write_text("raise RuntimeError('no\\nmore')\n")
    load_extensions([tmp_path], hooks=Hooks(), profiles=ProfileSet())
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "extension_import_failed"
    assert wire["fields"] == {"path": str(path), "error": "RuntimeError", "message": "no more"}


def test_shadowed_profile_names_the_profile(sink: Diagnostics, tmp_path: Path) -> None:
    for stem in ("a", "b"):
        (tmp_path / f"{stem}.py").write_text(_PROFILE)
    load_extensions([tmp_path], hooks=Hooks(), profiles=ProfileSet())
    fields = sink.retained()[0].to_wire()["fields"]
    assert (fields["profile"], fields["path"]) == ("reviewer", str(tmp_path / "b.py"))


def test_skill_without_frontmatter(sink: Diagnostics, tmp_path: Path) -> None:
    skill = tmp_path / "deploy" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("no frontmatter\n")
    load_skills([tmp_path])
    wire = sink.retained()[0].to_wire()
    assert (wire["event"], wire["severity"]) == ("skill_frontmatter_missing", "error")
    assert wire["fields"] == {"path": str(skill)}


def test_skill_name_warnings_name_the_skill(sink: Diagnostics, tmp_path: Path) -> None:
    skill = tmp_path / "x" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: Bad--Name\ndescription: d\n---\nbody\n")
    load_skills([tmp_path])
    assert {r.diagnostic.fields["skill"] for r in sink.retained()} == {"Bad--Name"}


async def test_failing_hook_handler(sink: Diagnostics) -> None:
    def boom(event: ContextEvent, ctx: object) -> ContextResult:
        raise ValueError("bad")

    hooks = Hooks()
    hooks.on("context", boom, source="/ext/bad.py", name="bad")
    await hooks.emit(ContextEvent(messages=[]))
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "hook_handler_failed"
    assert wire["fields"] == {
        "source": "/ext/bad.py",
        "error": "ValueError",
        "message": "bad",
        "hook": "bad",
        "path": "/ext/bad.py",
    }


def test_resumed_model_overridden(sink: Diagnostics, tmp_path: Path) -> None:
    session = Session.new(tmp_path / "s.jsonl", model="old")
    resume_identity(session, configured="new", configured_explicitly=True)
    session.close()
    wire = sink.retained()[0].to_wire()
    assert wire["event"] == "resume_model_overridden"
    assert wire["fields"] == {
        "recorded": "old",
        "using": "new",
        "model": "old",
        "session": str(tmp_path / "s.jsonl"),
    }


def test_truncated_session_line(sink: Diagnostics, tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    Session.new(path, model="m").close()
    with path.open("a") as f:
        f.write('{"type": "mess')
    Session.load(path).close()
    assert _events(sink) == ["session_trailing_line_truncated"]


def test_listing_sessions_reports_nothing_about_files_nobody_named(
    sink: Diagnostics, tmp_path: Path
) -> None:
    (tmp_path / "junk.jsonl").write_text("not json\n")
    list_sessions(tmp_path)
    assert sink.retained() == []


async def test_fork_without_session_is_a_runtime_diagnostic(tmp_path: Path) -> None:
    path = tmp_path / "p.py"
    path.write_text(
        'from midge.profiles import Profile\nP = Profile(name="p", description="d", prompt="x")\n'
    )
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


# --- reload keeps the view current ---


def _controls(ext: Path, skills: Path) -> Controls:
    return Controls(
        Agent(client=Client(), model="m", hooks=Hooks()),
        extension_sources=[ext],
        skill_sources=[skills],
    )


async def test_reload_replaces_a_fixed_file_and_leaves_the_other_target(tmp_path: Path) -> None:
    ext, skills = tmp_path / "ext", tmp_path / "skills"
    ext.mkdir()
    (ext / "broken.py").write_text("raise RuntimeError('no')\n")
    (skills / "deploy").mkdir(parents=True)
    (skills / "deploy" / "SKILL.md").write_text("no frontmatter\n")
    controls = _controls(ext, skills)

    await controls.reload()
    (ext / "broken.py").unlink()
    await controls.reload(["extensions"])

    assert [(r.diagnostic.event, r.scope) for r in controls.diagnostics.retained()] == [
        ("skill_frontmatter_missing", "reload"),
    ]


async def test_an_unchanged_broken_profile_is_retained_once(tmp_path: Path) -> None:
    ext, skills = tmp_path / "ext", tmp_path / "skills"
    ext.mkdir()
    skills.mkdir()
    (ext / "reviewer.py").write_text(_PROFILE)
    controls = _controls(ext, skills)

    await controls.reload()
    await controls.reload()

    assert _events(controls.diagnostics) == ["profile_tool_unknown"]


# Plain warnings reviewed as outside the rule in docs/diagnostics.md: failures
# of the work during a turn, protocol refusals, exits before `ready`, the TUI,
# and files nobody named. A new event belongs here only if it is one of those.
NOT_DIAGNOSTICS = {
    "bash_output_spilled", "bash_output_truncated", "bash_sigkill_escalated", "bash_timeout",
    "bash_unkillable", "bash_group_present", "compaction_failed", "host_request_timeout", "model_unknown",
    "model_unroutable", "provider_retry", "provider_stream_failed", "rpc_client_frame_too_long",
    "rpc_command_failed", "rpc_command_unknown", "rpc_line_too_long", "rpc_outbox_full",
    "rpc_prompt_failed", "rpc_write_failed", "session_scan_empty", "session_scan_headerless",
    "session_scan_unreadable", "session_scan_version", "startup_cancelled_by_hook",
    "startup_model_unregistered", "startup_profile_invalid", "startup_profile_unknown",
    "subagent_event_relay_failed", "subagent_forward_link_failed", "subagent_timeout",
    "subagent_transcript_failed", "tool_args_invalid", "tool_args_unusable",
    "tool_call_args_unparseable", "tool_call_repeated", "tool_calls_truncated", "tool_failed",
    "tool_not_found", "tool_result_image_dropped", "tool_result_truncated", "tui_command_failed",
    "tui_turn_failed", "turn_interrupted",
}

_PLAIN = re.compile(r'_logger\.(?:warning|error|exception|log)\(\s*(?:logging\.\w+,\s*)?"([a-z_]+)')


def test_every_plain_warning_is_one_reviewed_as_not_a_diagnostic() -> None:
    """A new decline must use `report`, or no client sees it."""
    found = {
        (str(path.relative_to(SRC)), event)
        for path in SRC.rglob("*.py")
        for event in _PLAIN.findall(path.read_text())
    }
    assert sorted(f for f in found if f[1] not in NOT_DIAGNOSTICS) == []
_BAD_SUBAGENT = '''
from midge.subagents import subagent


@subagent(description="d", prompt="p", tools=(), reasoning_effort="")
async def explore(question: str) -> str:
    """Open."""
    return question
'''


async def test_reload_validates_sub_agents_as_startup_does(tmp_path: Path) -> None:
    ext, skills = tmp_path / "ext", tmp_path / "skills"
    ext.mkdir()
    skills.mkdir()
    (ext / "explore.py").write_text(_BAD_SUBAGENT)
    controls = _controls(ext, skills)

    await controls.reload(["extensions"])

    assert _events(controls.diagnostics) == ["subagent_reasoning_effort_invalid"]
    assert "spawn_explore" not in controls.agent.tools


def test_an_exception_message_is_capped_by_payload_chars() -> None:
    set_message_cap(10)
    try:
        fields = failure(ValueError("x" * 25))
    finally:
        set_message_cap(0)
    assert fields == {"error": "ValueError", "message": "xxxxxxxxxx… (truncated, 15 chars)"}


def test_a_sub_agent_diagnostic_names_it_as_subagent(sink: Diagnostics) -> None:
    from midge.subagents import subagent
    from midge.subagents import validate as validate_subagents
    from midge.tools import ToolRegistry

    @subagent(description="d", prompt="p", tools=("nope",))
    async def explore(question: str) -> str:
        """Open."""
        return question

    emit(validate_subagents(ToolRegistry([explore])))
    assert sink.retained()[0].diagnostic.fields["subagent"] == "explore"


async def test_a_session_start_failure_clears_when_the_extensions_reload(tmp_path: Path) -> None:
    ext, skills = tmp_path / "ext", tmp_path / "skills"
    ext.mkdir()
    skills.mkdir()
    controls = _controls(ext, skills)
    with controls.diagnostics.loading("extensions", replace=False):
        report(_logger, "hook_handler_failed", hook="starter")
    assert _events(controls.diagnostics) == ["hook_handler_failed"]

    await controls.reload(["extensions"])

    assert controls.diagnostics.retained() == []
