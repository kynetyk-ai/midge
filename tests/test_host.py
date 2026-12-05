"""Host requests: `midge.host.request` answered over the RPC protocol."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from midge import host
from midge.agent import Agent
from midge.client import Client
from midge.host import HostRequestError, HostTimeout, HostUnavailable, request
from midge.rpc import RpcServer
from midge.rpc.client import MidgeClient
from midge.tools import ToolRegistry, tool
from tests.fakes import finish, install, say, whole_call
from tests.test_rpc import _Inbox, _Outbox, _wait_for


def _frames(outbox: _Outbox, kind: str) -> list[dict[str, Any]]:
    return [f for f in outbox.lines if f.get("type") == kind]


def _response(outbox: _Outbox, cmd_id: str) -> dict[str, Any]:
    return next(f for f in outbox.lines if f.get("type") == "response" and f.get("id") == cmd_id)


async def _send(inbox: _Inbox, cmd: dict[str, Any]) -> None:
    await inbox.feed_text(json.dumps(cmd) + "\n")


def _asking_agent(
    turns: list[list[Any]], *, timeout: float = 5.0, read_only: bool = False
) -> tuple[Agent, list[Any]]:
    results: list[Any] = []

    @tool(read_only=read_only)
    async def ask(question: str) -> str:
        """Ask the host."""
        try:
            answer = await request("test.ask", {"question": question}, timeout=timeout)
        except (HostUnavailable, HostRequestError, HostTimeout) as e:
            results.append(e)
            return f"{type(e).__name__}: {e}"
        results.append(answer)
        return str(answer)

    client = Client()
    install(client, turns)
    return Agent(client=client, model="m", tools=ToolRegistry([ask])), results


def _start(agent: Agent) -> tuple[RpcServer, _Inbox, _Outbox, asyncio.Task[None]]:
    server = RpcServer(agent)
    inbox, outbox = _Inbox(), _Outbox()
    task = asyncio.create_task(server.serve(read_line=inbox.read_line, write=outbox.write))
    return server, inbox, outbox, task


async def _stop(inbox: _Inbox, task: asyncio.Task[None]) -> None:
    inbox.close()
    await task


ONE_ASK = [
    [*whole_call("ask", '{"question": "why"}', id="c1"), finish("tool_use")],
    [say("ok"), finish()],
]


async def test_a_request_is_answered_and_returned_to_the_tool() -> None:
    agent, results = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"id": "k", "type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"id": "p", "type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "host_request")))
    req = _frames(outbox, "host_request")[0]
    assert req["kind"] == "test.ask"
    assert req["payload"] == {"question": "why"}
    assert req["tool_call_id"] == "c1"

    await _send(
        inbox,
        {"id": "a", "type": "host_response", "request_id": req["request_id"], "payload": "because"},
    )
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert _response(outbox, "k")["data"] == {"kinds": ["test.ask"]}
    assert _response(outbox, "a")["data"] == {"request_id": req["request_id"]}
    assert results == ["because"]
    result = _frames(outbox, "tool_result")[0]
    assert result["content"] == "because"
    assert not _frames(outbox, "host_request_cancelled")


async def test_an_error_answer_raises_in_the_tool() -> None:
    agent, results = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "host_request")))
    request_id = _frames(outbox, "host_request")[0]["request_id"]
    await _send(inbox, {"type": "host_response", "request_id": request_id, "error": "busy"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert isinstance(results[0], HostRequestError)
    assert str(results[0]) == "busy"


async def test_without_a_declaration_the_tool_is_told_at_once() -> None:
    agent, results = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert isinstance(results[0], HostUnavailable)
    assert not _frames(outbox, "host_request")


async def test_an_undeclared_kind_is_unavailable() -> None:
    agent, results = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["other.kind"]})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert isinstance(results[0], HostUnavailable)
    assert not _frames(outbox, "host_request")


async def test_an_empty_declaration_turns_the_channel_off() -> None:
    agent, results = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"id": "off", "type": "set_host_requests", "kinds": []})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert _response(outbox, "off")["data"] == {"kinds": []}
    assert isinstance(results[0], HostUnavailable)


async def test_a_timeout_cancels_the_request() -> None:
    agent, results = _asking_agent(ONE_ASK, timeout=0.05)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    request_id = _frames(outbox, "host_request")[0]["request_id"]
    await _send(
        inbox, {"id": "late", "type": "host_response", "request_id": request_id, "payload": 1}
    )
    await _wait_for(lambda: any(f.get("id") == "late" for f in outbox.lines))
    await _stop(inbox, task)

    assert isinstance(results[0], HostTimeout)
    assert _frames(outbox, "host_request_cancelled") == [
        {"type": "host_request_cancelled", "request_id": request_id, "reason": "timeout"}
    ]
    late = _response(outbox, "late")
    assert late["success"] is False
    assert late["error"] == f"no pending request {request_id!r}"


async def test_abort_while_waiting_cancels_the_request() -> None:
    agent, _ = _asking_agent(ONE_ASK)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: bool(_frames(outbox, "host_request")))
    request_id = _frames(outbox, "host_request")[0]["request_id"]
    await _send(inbox, {"id": "ab", "type": "abort"})
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert _response(outbox, "ab")["success"] is True
    assert _frames(outbox, "host_request_cancelled") == [
        {"type": "host_request_cancelled", "request_id": request_id, "reason": "aborted"}
    ]


async def test_concurrent_requests_carry_their_own_tool_call_ids() -> None:
    turns = [
        [
            *whole_call("ask", '{"question": "a"}', index=0, id="c1"),
            *whole_call("ask", '{"question": "b"}', index=1, id="c2"),
            finish("tool_use"),
        ],
        [say("ok"), finish()],
    ]
    agent, results = _asking_agent(turns, read_only=True)
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"type": "set_host_requests", "kinds": ["test.ask"]})
    await _send(inbox, {"type": "prompt", "message": "go"})
    await _wait_for(lambda: len(_frames(outbox, "host_request")) == 2)
    requests = {f["tool_call_id"]: f for f in _frames(outbox, "host_request")}
    assert set(requests) == {"c1", "c2"}
    assert requests["c1"]["request_id"] != requests["c2"]["request_id"]
    for call_id in ("c2", "c1"):
        await _send(
            inbox,
            {
                "type": "host_response",
                "request_id": requests[call_id]["request_id"],
                "payload": f"answer {requests[call_id]['payload']['question']}",
            },
        )
    await _wait_for(lambda: bool(_frames(outbox, "agent_settled")))
    await _stop(inbox, task)

    assert sorted(results) == ["answer a", "answer b"]


async def test_get_state_reports_the_declared_kinds() -> None:
    agent, _ = _asking_agent([])
    _, inbox, outbox, task = _start(agent)

    await _send(inbox, {"id": "s0", "type": "get_state"})
    await _send(inbox, {"type": "set_host_requests", "kinds": ["b.kind", "a.kind"]})
    await _send(inbox, {"id": "s1", "type": "get_state"})
    await _wait_for(lambda: any(f.get("id") == "s1" for f in outbox.lines))
    await _stop(inbox, task)

    assert _response(outbox, "s0")["data"]["host_requests"] == []
    assert _response(outbox, "s1")["data"]["host_requests"] == ["a.kind", "b.kind"]


@pytest.mark.parametrize(
    ("cmd", "error"),
    [
        ({"kinds": "test.ask"}, "`kinds` is required and must be a list of strings"),
        ({"kinds": [1]}, "`kinds` is required and must be a list of strings"),
        ({"kinds": ["Bad Kind"]}, "invalid request kind: 'Bad Kind'"),
    ],
)
async def test_set_host_requests_refuses_bad_kinds(cmd: dict[str, Any], error: str) -> None:
    agent, _ = _asking_agent([])
    _, inbox, outbox, task = _start(agent)
    await _send(inbox, {"id": "k", "type": "set_host_requests", **cmd})
    await _wait_for(lambda: any(f.get("id") == "k" for f in outbox.lines))
    await _stop(inbox, task)
    assert _response(outbox, "k")["success"] is False
    assert _response(outbox, "k")["error"] == error


@pytest.mark.parametrize(
    ("cmd", "error"),
    [
        ({"payload": 1}, "`request_id` is required and must be a non-empty string"),
        ({"request_id": "hr-1"}, "exactly one of `payload` or `error` is required"),
        (
            {"request_id": "hr-1", "payload": 1, "error": "x"},
            "exactly one of `payload` or `error` is required",
        ),
        ({"request_id": "hr-1", "error": ""}, "`error` must be a non-empty string"),
        ({"request_id": "hr-9", "payload": 1}, "no pending request 'hr-9'"),
    ],
)
async def test_host_response_refuses_bad_answers(cmd: dict[str, Any], error: str) -> None:
    agent, _ = _asking_agent([])
    _, inbox, outbox, task = _start(agent)
    await _send(inbox, {"id": "r", "type": "host_response", **cmd})
    await _wait_for(lambda: any(f.get("id") == "r" for f in outbox.lines))
    await _stop(inbox, task)
    assert _response(outbox, "r")["success"] is False
    assert _response(outbox, "r")["error"] == error


async def test_the_channel_is_unbound_when_the_server_stops() -> None:
    agent, _ = _asking_agent([])
    server, inbox, outbox, task = _start(agent)
    await _send(inbox, {"id": "s", "type": "get_state"})
    await _wait_for(lambda: any(f.get("id") == "s" for f in outbox.lines))
    assert host.bound() is server.host
    await _stop(inbox, task)
    assert host.bound() is None


async def test_request_with_no_host_is_unavailable() -> None:
    assert host.bound() is None
    with pytest.raises(HostUnavailable, match="no host is connected"):
        await request("test.ask", {})


@pytest.mark.parametrize(
    ("kind", "payload", "timeout", "exc"),
    [
        ("Bad", {}, 1.0, ValueError),
        ("ok.kind", [], 1.0, TypeError),
        ("ok.kind", {"x": object()}, 1.0, TypeError),
        ("ok.kind", {}, 0, ValueError),
    ],
)
async def test_request_validates_its_arguments(
    kind: str, payload: Any, timeout: float, exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        await request(kind, payload, timeout=timeout)


def test_the_client_sends_answers_and_declarations() -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    def fake_request(type: str, **params: Any) -> Any:
        sent.append((type, params))
        return {"kinds": params.get("kinds")}

    client = object.__new__(MidgeClient)
    client.request = fake_request  # type: ignore[method-assign]
    assert client.set_host_requests(["test.ask"]) == ["test.ask"]
    client.respond("hr-1", {"answer": 42})
    client.respond("hr-2", error="no")
    assert sent == [
        ("set_host_requests", {"kinds": ["test.ask"]}),
        ("host_response", {"request_id": "hr-1", "payload": {"answer": 42}}),
        ("host_response", {"request_id": "hr-2", "error": "no"}),
    ]
