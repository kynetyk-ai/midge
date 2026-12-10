# Diagnostics

A diagnostic says that midge declined, dropped or degraded something it was configured or asked to
use: a profile naming a tool that does not exist, an extension that failed to import, a skill
without frontmatter, a resumed session whose model is no longer registered. Each one is logged as a
warning, as before, and is also available as data to an RPC client, which otherwise sees only an
absence: a profile missing from `get_profiles`, a tool missing from a profile. The code is
[`src/midge/diagnostics.py`](../src/midge/diagnostics.py).

## The rule

Whenever midge declines, drops or degrades something it was configured or asked to use, it reports
a diagnostic with `diagnostics.report`. Logging the condition alone is not enough.

What qualifies is an input midge did not use as given: configuration, extension and skill files,
profiles, sub-agents, the model registry, the session file it opens, a flag, a requested option.
These do not qualify:
- a failure of the work itself during a turn (a tool error, a provider retry, a timeout), which is
  reported in the turn, in the `tool_result`, `error` or `compaction_end` frames;
- a file nobody named, such as an unreadable transcript skipped while `list_sessions` or
  `--continue` scans the session directory.

## Shape

| Field | Meaning |
|---|---|
| `event` | A stable `snake_case` name, the same as the log line's event |
| `severity` | `error`: the thing is not used at all. `warning`: it is used anyway, or replaced by a fallback |
| `scope` | `startup` (before `ready`), `reload` (during a `reload` command) or `runtime` |
| `fields` | Object of string values |
| `agent` | Present only when a sub-agent reported it: the envelope its other frames carry ([rpc](rpc.md#from-a-sub-agent)) |

**Subject fields** have conventional names, so a client can attribute a diagnostic to what it
supplied without knowing the event:

| Field | Subject |
|---|---|
| `path` | A file or directory, whenever the subject is one |
| `profile`, `tool`, `hook`, `skill`, `subagent`, `model`, `provider` | The named thing |
| `session` | The transcript file |

A diagnostic about a profile, hook or skill also carries the `path` of the file that declared it.
Some events keep an older field beside the conventional one (`name`, `source`, `dir`, `recorded`,
and `agent` on `subagent_*` events, which is the sub-agent's name). The conventional field is the
one to read. The top-level `agent` key is different: it says which sub-agent *reported* the
diagnostic, not what it is about.

**A failure** is described by `error` (the exception's type) and `message` (its text on one line,
capped at `[log] payload_chars`, as a DEBUG payload is).

Event names are part of the [RPC contract](rpc.md#compatibility): a new event is additive, and
renaming or removing one is a protocol version bump. Fields may be added.

## Reporting one

```python
from midge.diagnostics import failure, report

report(_logger, "skill_frontmatter_missing", severity="error", path=path)
report(_logger, "extension_import_failed", severity="error", exc_info=e, path=f, **failure(e))
```

`report` logs through the module's own logger, in the [message format](logging.md#message-format)
(`skill_frontmatter_missing path=/x/SKILL.md`), at `WARNING` whatever the severity. It also records
the diagnostic in the active `Diagnostics`, if one is bound. A loader therefore does not need to
know who is listening, and code run outside an entrypoint (a test, an embedder that bound nothing)
only logs. Field values are stored as strings.

Producers that run before logging is configured, such as `Config.load`, return `Diagnostic`
objects instead; the entrypoint passes them to `config.emit`, which reports each one.

## What is retained

`get_diagnostics` describes the current state rather than a history:

- **Loading a target** (`extensions`, which covers profiles and sub-agents, or `skills`) collects
  what it reports. Loading that target again, at a `reload`, replaces them. A file that was fixed
  stops being reported, and a reload of one target leaves the other's alone.
- **A failing `session_start` handler** belongs to its extension, so it is held with the
  `extensions` target and cleared when the extensions reload. `session_start` does not run again,
  so the reload cannot tell whether the handler is fixed.
- **Other startup diagnostics** concern inputs nothing re-reads (configuration, the model registry,
  the session that was resumed), so they stay.
- **Runtime diagnostics** are delivered and not retained.

The entrypoint binds one `Diagnostics` around the whole process. Startup lasts until the RPC server
sends `ready`. `Controls.reload` collects under the `reload` scope.

## Over RPC

`get_diagnostics` returns the retained ones, which is how a client learns what happened before it
connected. Every diagnostic reported after `ready` is pushed as a `diagnostic` frame. See
[rpc](rpc.md).

**A refusal that stops startup** happens before `ready`, so it cannot be a diagnostic. This covers
an invalid or unknown `--profile`, an unregistered `--model`, and a `session_start` hook that
cancels. midge exits with the reason on stderr, which `MidgeClient` puts in its `ProtocolError`.
The `profile_*` diagnostic explaining why a profile failed validation is lost with the process. A
client that needs it can start without `--profile`, read `get_diagnostics`, then send `use_profile`.
