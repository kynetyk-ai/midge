"""A hook source whose handlers raise, for e2e/scenarios/rpc_diagnostics.py.

midge swallows a failing handler and carries on, so the only trace is the
`hook_handler_failed` diagnostic: at startup for `session_start`, and as a
pushed frame for `turn_start`.
"""


def _fail_start(event, ctx):
    raise RuntimeError("session_start fixture failure")


def _fail_turn(event, ctx):
    raise RuntimeError("turn_start fixture failure")


def register_hooks(hooks):
    hooks.on("session_start", _fail_start)
    hooks.on("turn_start", _fail_turn)
