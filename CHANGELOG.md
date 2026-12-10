# Changelog

All notable changes to midge are documented here.

midge uses [Semantic Versioning]. Before 1.0.0, a minor version may introduce breaking changes.

The RPC protocol has its own version number, carried in the `protocol` field of the `ready` frame (and echoed by `get_state`), which changes only when the wire format changes. See [docs/rpc.md](docs/rpc.md).

[Semantic Versioning]: https://semver.org/

## [Unreleased]

### Added

- Diagnostics over RPC: whatever midge declines, drops or degrades (a profile naming an unknown tool, an extension that fails to import, a skill without frontmatter, a resumed session's unavailable model, a failing hook handler, …) is reported as `{event, severity, scope, fields}`. `get_diagnostics` returns startup diagnostics and the latest reload's; each one reported after `ready` is pushed as a `diagnostic` frame. Stderr output is unchanged. `MidgeClient.get_diagnostics()`. See `docs/diagnostics.md` (#211).
- RPC into a Docker Sandbox over `sbx exec -i`, documented in `docs/running.md` and checked by `e2e/scenarios/sandbox_rpc.py`.
- `MidgeClient(max_frame_bytes=...)` and `MidgeClient.stderr_tail()`.
- `reasoning_effort` in a `[models.*]` entry, sent with every request for that model (#192).
- Host requests: an extension tool can ask the RPC host and await the answer with `midge.host.request` (`docs/host.md`). The host turns the channel on per kind with `set_host_requests`, answers `host_request` frames with `host_response`, and sees `host_request_cancelled` on timeout or abort; `get_state` reports the declared kinds. `MidgeClient.set_host_requests()` and `MidgeClient.respond()` (#195).
- `reasoning_effort` on `Profile` and `@subagent`, overriding the model's `[models.*]` value for requests made under that profile or by that sub-agent. `get_profiles` reports it (#196).
- `max_output_tokens` in a `[models.*]` entry, on `Profile` and on `@subagent`, capping the tokens one response may generate, with the same precedence as `reasoning_effort`. Sent as `max_output_tokens` on the Responses API and as `max_tokens` on chat completions. Unset sends no cap. `get_profiles` reports it (#166).
- `usage` (`{input, output, cached}`) on the `assistant_message_end` RPC frame when the provider reported token counts (#191).
- The TUI asks whether to trust a project folder before applying its `.midge/config.toml`, and records trusted folders in `[tui] trust_file` (default `~/.midge/trusted.json`, personal config only). An untrusted project's file is ignored with `config_project_untrusted` and an on-screen notice. RPC and headless runs are unchanged (#185).
- Prompt caching for OpenAI: the `openai` adapter sends `prompt_cache_key` derived from the session id, and `openai-compatible` does so when its host is api.openai.com. Each sub-agent run gets its own key. `[cache] retention` (`MIDGE_CACHE_RETENTION`) sends `prompt_cache_retention` (#167).
- The `openai-compatible` adapter reads streamed reasoning (`reasoning` or `reasoning_content`) and midge logs it: `reasoning_chars` on the DEBUG `provider_response` line, `provider_response_no_visible_content` at INFO for a response with output tokens or reasoning but no text or tool call, and `turn_ended_empty` when a turn ends on a reply with neither. Reasoning text is not kept (#165).
- A guard against a model repeating one tool call: after `[agent] repeat_limit` (default 5) consecutive calls with the same tool, arguments and result, the result is replaced by a message saying the model is repeating itself, and `tool_call_repeated` is logged (#194).

### Changed

- `reload` validates sub-agents, as startup does, so one with an unregistered model or an invalid setting is dropped with a diagnostic instead of being bound (#211).
- Some warning lines gain conventional subject fields after the existing ones: `profile=` on `profile_name_shadowed`, `skill=` on `skill_name_*`, `tool=` on `tools_builtin_unknown`, `hook=` and `path=` on `hook_handler_failed`, `path=` on `continue_nothing_to_resume`, `model=` and `session=` on `resume_model_*`, `open_session_model_differs` and (`session=`) `resume_profile_unavailable`. `extension_import_failed`, `extension_register_hooks_failed`, `hook_handler_failed`, `skill_dir_unreadable`, `skill_unreadable` and `skill_frontmatter_invalid` carry `error=` (the exception type) and `message=` (its text on one line, capped at `[log] payload_chars`). `subagent_*` diagnostics gain `subagent=` (#211).
- `MidgeClient` treats the server's output as untrusted: it drops frames over 64 MiB instead of buffering without bound, and captures the server's stderr (control characters escaped) instead of passing it to the host's terminal. A server that exits before `ready` now has its last stderr line in the `ProtocolError`.
- Sandbox kit: the `sandbox-env` skill tells the agent whether the project is mounted or a `--clone` copy, and that under `--clone` only committed work reaches the user (#189).
- Sandbox kit: Miniforge is pinned to 26.9.4-2 and its installer is checked against the published SHA-256; midge is pinned by full commit id (`args.ref` accepts only a 40-character commit) and the build fails if the checkout differs (#187).
- A default skill directory that does not exist is logged at DEBUG instead of WARNING; a missing `--skill-dir` or configured `system_dir` still warns (#190).

### Fixed

- A profile selected at startup (`--profile`, a resumed session's profile, or `[profiles] default`) no longer limits later `use_profile` switches to its own tools; a switch projects from every discovered tool (#176).
- RPC: a client that stops reading no longer stops the server from reading commands. Responses, `queue_update`, `agent_settled`, `error` from an abort and host-request frames skip the outbox bound, so `abort` is handled while the outbox is full. A prompt sent as a run settles into a stalled client now starts a run instead of being queued as a follow-up nothing takes (#183).
- Container images (root `Dockerfile`, sandbox kit) run midge under `tini`, so a process the agent backgrounds and abandons is reaped instead of staying a zombie. SIGTERM and SIGHUP still reach midge (#184).
- RPC: once a write to the client fails, `rpc_write_failed` is logged once with its traceback and later frames are dropped without logging until stdin closes, instead of one traceback per frame (#184).

## [0.1.0] - 2026-10-03

Install: `pipx install "midge[tui] @ git+https://github.com/kynetyk-ai/midge@v0.1.0"`; without `[tui]` only `midge --rpc` is available.

### Added

- Streaming agent loop against OpenAI's Responses API or any chat-completions server.
- Retries that respect `Retry-After` headers.
- Model registry for using several provider services at once.
- `@tool` decorator turns an async function into a callable tool with auto-generated schema.
- Built-in coding tools: `read`, `ls`, `grep` (read-only), `write`, `edit`, `bash`.
- Extension loader: `.py` files in `--extension-dir` directories add tools, hooks, sub-agents and profiles.
- Agent Skills: `SKILL.md` directory format for domain-specific instructions, listed in the system prompt.
- Sub-agents: `@subagent` creates `spawn_*` tools that run a nested agent with its own prompt and tool subset.
- Profiles: named bundles of system prompt, model, tools and active hooks, selected via `--profile`.
- Hooks for lifecycle events: block or rewrite tool calls, patch results, reshape requests.
- Append-only JSONL session transcripts, enabled by default.
- Post-turn compaction summarizes old turns when history exceeds a token threshold.
- Textual TUI with session management and profile switching.
- TUI asks before running any tool that is not read-only (on by default, `[tui] approve_tools`); RPC never asks.
- JSON-on-stdio RPC protocol for driving the agent from another program.
- RPC mode persists the conversation to the transcript and resumes it on restart.
- The RPC server's first frame is `ready`, carrying the protocol version. The protocol reference lives in `docs/rpc.md`, with a compatibility policy, and is pinned by a golden-frame test.
- Mutating tool calls run serially in order; read-only calls may overlap.
- Missing or rejected API key reported as a sentence before the first prompt, rather than as an error repr.
- Configuration in `.midge/config.toml` (project) and `~/.midge/config.toml` (user), with precedence flag > environment > file > default. See [docs/config.md](docs/config.md).
- `--session`, `--continue` and `--no-session` flags for session control.
- `--compaction-threshold` and `--compaction-keep-recent` flags.
- `midge --version` and `python -m midge` as entrypoints.
- Configurable system prompt via `[agent] system_prompt` in config.
- Optional built-in coding tools via `[tools] builtin = false`.
- The skills catalogue is shown only when some tool can open a file by path.
- Retargeting guide in `docs/retargeting.md`, with tested code blocks.
- Sub-agent events forwarded to RPC clients with correlation metadata.
- `midge.rpc.client.MidgeClient`: a standard-library client for `midge --rpc` that checks the protocol version, matches responses to requests, and streams a prompt's events until `agent_settled`.

### Changed

- Package description corrected in `pyproject.toml`.
- CONTRIBUTING.md branch rule corrected to match CLAUDE.md (feature branches from `develop`).
- Single source for the version: `midge.__version__` now reads from pyproject metadata.
- This CHANGELOG added.
- `py.typed` marker added so type checkers recognize midge as a typed package.
- Textual moved to an optional `tui` extra; `pip install midge` is enough for `midge --rpc`, and `pip install midge[tui]` adds the TUI.
- Compaction now also runs between model requests inside a long turn, so an autonomous run's context stays bounded.
- CI runs across Python 3.11–3.13 and macOS; `scripts/smoke_wheel.py` builds the wheel, installs it in a clean venv, and runs one RPC round trip.
- Both the root Dockerfile and the sandbox kit install the built wheel instead of doing an in-source Poetry install.

### Fixed

- `midge --rpc` no longer hangs when stdin is `/dev/null` or a regular file.

[Unreleased]: https://github.com/kynetyk-ai/midge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kynetyk-ai/midge/releases/tag/v0.1.0
