# Host requests

An extension tool can ask the RPC host a question and wait for the answer, without ending the turn. The host is the program driving midge over [RPC](rpc.md), such as an orchestrator. The implementation is [`src/midge/host.py`](../src/midge/host.py).

```python
from midge.host import HostUnavailable, request
from midge.tools import tool


@tool
async def ask_orchestrator(question: str) -> str:
    """Ask the orchestrator for help when you are stuck."""
    try:
        return str(await request("ask_orchestrator", {"question": question}, timeout=600))
    except HostUnavailable:
        return "No orchestrator is available; continue on your own."
```

## `request(kind, payload, *, timeout=600)`

- `kind` names what is being asked. It must match `^[a-z][a-z0-9_.]*$`.
- `payload` is a dict that can be serialized to JSON.
- The call returns the host's `payload`, which may be any JSON value.

| Raised | When |
|---|---|
| `HostUnavailable` | At once, when no RPC host is connected (the TUI), or the host has not declared `kind` |
| `HostRequestError` | The host answered with an error; its text is the message |
| `HostTimeout` | No answer within `timeout` seconds |
| `ValueError`, `TypeError` | An invalid `kind`, `payload` or `timeout` |

If the turn is aborted while the tool waits, the tool is cancelled like any other.

## Turning it on

The channel is off until the host declares the kinds it answers with the RPC command `set_host_requests`. A host that does not know about host requests therefore never leaves a tool waiting. `get_state` reports the declared kinds as `host_requests`, so a tool or its host can check them.

## On the wire

Each request is a `host_request` frame carrying a `request_id`, the `kind`, the `payload` and the id of the waiting tool call. The host answers with a `host_response` command. A request that times out or is aborted produces a `host_request_cancelled` frame. The frames and commands are specified in [rpc](rpc.md#host-requests).

The question and answer are recorded in the transcript as the tool's call and result, like any other tool.
