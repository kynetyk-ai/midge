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
profiles, sub-agents, the model registry, a session file, a flag, a requested option. A failure of
the work itself during a turn (a tool error, a provider retry, a timeout) is not a diagnostic; it
is reported in the turn, in the `tool_result`, `error` or `compaction_end` frames.

## Shape

| Field | Meaning |
|---|---|
| `event` | A stable `snake_case` name, the same as the log line's event |
| `severity` | `error`: the thing is not used at all. `warning`: it is used anyway, or replaced by a fallback |
| `scope` | `startup`, `reload` (during a `reload` command) or `runtime` |
| `fields` | Object of string values |

Subject fields have conventional names, so a client can attribute a diagnostic to what it supplied
without knowing the event: `path` (whenever the subject is a file or directory), `profile`, `tool`,
`hook`, `skill`, `agent` (a sub-agent), `model`, `provider`, `session`. A diagnostic about a profile
carries both `profile` (or `name`, for one that has no usable name) and the `path` of the file that
declared it.

Event names are part of the [RPC contract](rpc.md#compatibility): a new event is additive, and
renaming or removing one is a protocol version bump. Fields may be added.

## Reporting one

```python
from midge.diagnostics import report

report(_logger, "skill_frontmatter_missing", severity="error", path=path)
```

`report` logs through the module's own logger, in the [message format](logging.md#message-format)
(`skill_frontmatter_missing path=/x/SKILL.md`), at `WARNING` whatever the severity. It also records
the diagnostic in the active `Diagnostics`, if one is bound. A loader therefore does not need to
know who is listening, and code run outside an entrypoint (a test, an embedder that bound nothing)
only logs.

Producers that run before logging is configured, such as `Config.load`, return `Diagnostic`
objects instead; the entrypoint passes them to `config.emit`, which reports each one.

## Where they go

The entrypoint binds one `Diagnostics` before anything can report. It retains every startup
diagnostic and those of the latest `reload`, which replace the previous reload's; runtime ones are
delivered and not retained. `Controls` holds it, and `Controls.reload` collects under the `reload`
scope.

Over RPC, `get_diagnostics` returns the retained ones, which is how a client learns what happened
before it connected, and every diagnostic reported after `ready` is pushed as a `diagnostic` frame.
See [rpc](rpc.md).
