"""The streaming state machine and the retry policy — provider-independent.

Driven by `FakeProvider`, so these tests say nothing about any wire format.
Chunk parsing lives in `test_providers_openai.py`; the last section here runs a
few SDK-shaped chunks through the real adapter so the seam between `decode` and
this state machine stays exercised.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncGenerator, AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import httpx
import openai
import pytest

from midge import client as client_module
from midge.client import (
    Client,
    Done,
    Error,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from midge.config import ModelOptions, ProviderConfig
from midge.messages import Message, TextContent, ToolCall, UserMessage
from midge.providers import Delta, ModelRegistry
from midge.providers.openai_compat import CoolOff, OpenAIProvider
from tests.fakes import (
    FakeProvider,
    finish,
    install,
    install_provider,
    say,
    tcall,
    tokens,
)

USER: list[Message] = [UserMessage(content="x")]


async def _collect(it: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [ev async for ev in it]


async def _run(client: Client) -> list[StreamEvent]:
    return await _collect(client.stream(messages=USER, model="gpt-4o"))


def _status_error(
    status: int, headers: dict[str, str] | None = None, model: str | None = None
) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://x", json={"model": model} if model else None)
    response = httpx.Response(status_code=status, request=request, headers=headers)
    return openai.APIStatusError("boom", response=response, body=None)


def _waits(caplog: pytest.LogCaptureFixture) -> list[tuple[float, str]]:
    """The delay and its origin, off the `provider_retry` line.

    The log is the only place the chosen wait is observable, which is the point
    — a hint that was parsed but silently not honoured would be invisible.
    """
    out: list[tuple[float, str]] = []
    for record in caplog.records:
        message = record.getMessage()
        if not message.startswith("provider_retry "):
            continue
        fields = dict(p.split("=", 1) for p in message.split(" ")[1:])
        out.append((float(fields["delay"]), fields["source"]))
    return out


# --- assembling a response ------------------------------------------------


async def test_simple_text_response() -> None:
    client = Client()
    install(client, [[say("hel"), say("lo"), finish()]])

    events = await _run(client)

    assert [type(e) for e in events] == [
        StreamStart,
        TextStart,
        TextDelta,
        TextDelta,
        TextEnd,
        Done,
    ]
    done = events[-1]
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "hello"
    assert done.message.stop_reason == "stop"


async def test_tool_call_response() -> None:
    client = Client()
    install(
        client,
        [
            [
                tcall(index=0, id="c1", name="read", args='{"path"'),
                tcall(index=0, args=': "/etc/hosts"}'),
                finish("tool_use"),
            ]
        ],
    )

    events = await _run(client)

    ends = [e for e in events if isinstance(e, ToolCallEnd)]
    assert len(ends) == 1
    assert ends[0].tool_call.name == "read"
    assert ends[0].tool_call.arguments == {"path": "/etc/hosts"}
    assert any(isinstance(e, ToolCallStart) for e in events)
    assert any(isinstance(e, ToolCallDelta) for e in events)


async def test_text_then_tool_call_keeps_both_blocks() -> None:
    client = Client()
    install(
        client,
        [
            [
                say("thinking"),
                tcall(index=0, id="c1", name="read", args='{"path":"a"}'),
                finish("tool_use"),
            ]
        ],
    )

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], TextContent)
    assert isinstance(done.message.content[1], ToolCall)


async def test_parallel_tool_calls_are_tracked_by_index() -> None:
    client = Client()
    install(
        client,
        [
            [
                tcall(index=0, id="c1", name="read", args='{"path":'),
                tcall(index=1, id="c2", name="read", args='{"path":'),
                tcall(index=0, args='"a"}'),
                tcall(index=1, args='"b"}'),
                finish("tool_use"),
            ]
        ],
    )

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    calls = [c for c in done.message.content if isinstance(c, ToolCall)]
    assert [c.id for c in calls] == ["c1", "c2"]
    assert [c.arguments for c in calls] == [{"path": "a"}, {"path": "b"}]


async def test_a_missing_id_falls_back_to_the_index() -> None:
    client = Client()
    install(client, [[tcall(index=3, name="read", args="{}"), finish("tool_use")]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], ToolCall)
    assert done.message.content[0].id == "call_3"


async def test_a_stream_with_no_stop_reason_still_stops() -> None:
    client = Client()
    install(client, [[say("hi")]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert done.message.stop_reason == "stop"


async def test_provider_state_is_kept_on_the_message() -> None:
    # The core stores it for the provider's next `encode` and never reads it.
    client = Client()
    install(client, [[say("hi"), Delta(stop_reason="stop", extra={"opaque": [1]})]])

    done = (await _run(client))[-1]

    assert isinstance(done, Done)
    assert done.message.extra == {"opaque": [1]}


async def test_invalid_tool_call_arguments_become_empty_dict() -> None:
    # Executing a call whose arguments are unknown is worse than failing it, so
    # the parse error is recorded rather than guessed at.
    client = Client()
    install(client, [[tcall(index=0, id="c1", name="x", args="not json"), finish("tool_use")]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    tc = done.message.content[0]
    assert isinstance(tc, ToolCall)
    assert tc.arguments == {}
    assert tc.arguments_error is not None


async def test_partial_is_the_same_object_in_every_event() -> None:
    # Consumers hold the reference handed out by StreamStart, so it must never be
    # rebound.
    client = Client()
    install(client, [[say("a"), finish()]])

    events = await _run(client)
    partials = {id(getattr(e, "partial", None)) for e in events if hasattr(e, "partial")}
    assert len(partials) == 1


# --- usage ----------------------------------------------------------------


async def test_usage_is_captured() -> None:
    client = Client()
    install(client, [[say("hi"), finish(), tokens(input=1200, output=35, cached=1024)]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert done.message.usage is not None
    assert (done.message.usage.input, done.message.usage.cached) == (1200, 1024)


async def test_a_usage_only_chunk_does_not_disturb_content() -> None:
    client = Client()
    install(client, [[say("hi"), tokens(input=5, output=1), finish()]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert len(done.message.content) == 1
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "hi"


async def test_usage_from_a_failed_attempt_does_not_survive_a_retry() -> None:
    client = Client(retry_base_delay=0)
    install(
        client,
        [
            [tokens(input=999, output=999), _status_error(503)],
            [say("ok"), finish()],
        ],
    )

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert done.message.usage is None


# --- failure and cancellation ---------------------------------------------


async def test_error_during_stream_emits_an_error_event() -> None:
    client = Client()
    install(client, [[RuntimeError("upstream blew up")]])

    last = (await _run(client))[-1]
    assert isinstance(last, Error)
    assert last.message.stop_reason == "error"
    assert "upstream blew up" in (last.message.error_message or "")


async def test_cancellation_emits_aborted_and_reraises() -> None:
    client = Client()

    class _Hang(FakeProvider):
        async def open(self, body: dict[str, Any]) -> AsyncIterator[Any]:
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

    client.provider = _Hang()
    collected: list[StreamEvent] = []

    async def run() -> None:
        async for ev in client.stream(messages=USER, model="gpt-4o"):
            collected.append(ev)

    task = asyncio.create_task(run())
    for _ in range(10):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(1):
            await task

    last = collected[-1]
    assert isinstance(last, Error)
    assert last.message.stop_reason == "aborted"


# --- retry policy ---------------------------------------------------------


async def test_retries_then_succeeds() -> None:
    client = Client(retry_base_delay=0)
    provider = install_provider(client, [[_status_error(503)], [say("second"), finish()]])

    done = (await _run(client))[-1]

    assert provider.attempts == 2
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "second"


async def test_retry_exhausted_emits_error() -> None:
    client = Client(retry_base_delay=0, max_attempts=2)
    provider = install_provider(client, [[_status_error(503)], [_status_error(503)]])

    assert isinstance((await _run(client))[-1], Error)
    assert provider.attempts == 2


async def test_non_retryable_fails_on_the_first_attempt() -> None:
    client = Client(retry_base_delay=0)
    provider = install_provider(client, [[_status_error(400)]])

    assert isinstance((await _run(client))[-1], Error)
    assert provider.attempts == 1


async def test_no_retry_once_content_has_been_yielded() -> None:
    # A mid-stream drop after deltas escaped cannot be replayed: the consumer has
    # already seen part of the response.
    client = Client(retry_base_delay=0)
    provider = install_provider(
        client,
        [
            [say("hello"), _status_error(503)],
            [say("second"), finish()],
        ],
    )

    events = await _run(client)

    assert provider.attempts == 1
    last = events[-1]
    assert isinstance(last, Error)
    assert isinstance(last.message.content[0], TextContent)
    assert last.message.content[0].text == "hello"


async def test_retry_discards_partial_state_from_the_failed_attempt() -> None:
    # The failed attempt buffered nothing that escaped, so the retry starts from
    # an empty message rather than inheriting it.
    client = Client(retry_base_delay=0)
    install(client, [[_status_error(503)], [say("clean"), finish()]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert len(done.message.content) == 1
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "clean"


async def test_cancellation_during_retry_backoff_propagates() -> None:
    # The whole reason the backoff sleep is ours rather than the SDK's: the SDK's
    # sleep ignores cancellation, so Ctrl+C during it would do nothing.
    client = Client(retry_base_delay=3600)
    provider = install_provider(client, [[_status_error(503)], [_status_error(503)]])
    collected: list[StreamEvent] = []

    async def run() -> None:
        async for ev in client.stream(messages=USER, model="gpt-4o"):
            collected.append(ev)

    task = asyncio.create_task(run())
    for _ in range(10):
        await asyncio.sleep(0)

    # Parked in the backoff: the first attempt is spent, the second not started.
    assert provider.attempts == 1
    assert not task.done()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(1):
            await task

    assert provider.attempts == 1
    assert [type(e) for e in collected] == [StreamStart]


# --- choosing the wait ----------------------------------------------------
#
# These assert on the delay rather than on elapsed time, and keep the real
# waits in the tens of milliseconds. Where a hint has to *beat* the backoff,
# the backoff is set absurdly high and the test is given a timeout — so an
# ignored hint fails in a second rather than parking the suite for an hour.


async def test_a_rate_limit_hint_replaces_the_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = Client(retry_base_delay=3600, retry_max_delay=3600)
    provider = install_provider(
        client,
        [[_status_error(429, {"retry-after-ms": "50"})], [say("ok"), finish()]],
    )

    with caplog.at_level(logging.WARNING, logger="midge.client"):
        async with asyncio.timeout(5):
            done = (await _run(client))[-1]

    assert provider.attempts == 2
    assert isinstance(done, Done)
    assert _waits(caplog) == [(0.05, "header")]


async def test_a_hint_longer_than_the_ceiling_is_capped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The whole reason the ceiling exists: an hour is a wedged turn.
    client = Client(retry_base_delay=3600, retry_max_delay=0.01)
    install(client, [[_status_error(429, {"retry-after": "3600"})], [say("ok"), finish()]])

    with caplog.at_level(logging.WARNING, logger="midge.client"):
        async with asyncio.timeout(5):
            await _run(client)

    assert _waits(caplog) == [(0.01, "header")]


async def test_a_rate_limit_without_a_hint_falls_back_to_the_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = Client(retry_base_delay=0.01)
    install(client, [[_status_error(429)], [say("ok"), finish()]])

    with caplog.at_level(logging.WARNING, logger="midge.client"):
        await _run(client)

    [(delay, source)] = _waits(caplog)
    assert source == "backoff"
    assert 0 <= delay <= 0.01


@pytest.mark.parametrize("fraction", [0.25, 0.75])
async def test_the_backoff_is_jittered(
    fraction: float,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Full jitter: a random point inside the window rather than its endpoint.
    # The log rounds delays to two decimals, so it cannot distinguish a draw
    # from the ceiling — observe the actual requested sleeps instead, and pin
    # the draw with controlled randomness. If jitter is removed the draws are
    # never requested and the recorded delays are the ceilings exactly.
    client = Client(retry_base_delay=0.02, max_attempts=4)
    provider = install_provider(
        client,
        [
            [_status_error(503)],
            [_status_error(503)],
            [_status_error(503)],
            [say("ok"), finish()],
        ],
    )

    requested: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        requested.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(random, "uniform", lambda a, b, f=fraction: a + f * (b - a))

    with caplog.at_level(logging.WARNING, logger="midge.client"):
        await _run(client)

    ceilings = [0.02, 0.04, 0.08]
    assert [source for _, source in _waits(caplog)] == ["backoff"] * 3
    assert provider.attempts == 4
    assert requested == pytest.approx([f * c for f, c in zip([fraction] * 3, ceilings, strict=True)])
    assert all(0 <= delay < c for delay, c in zip(requested, ceilings, strict=True))


async def test_the_ceiling_also_caps_the_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = Client(retry_base_delay=3600, retry_max_delay=0.01)
    install(client, [[_status_error(503)], [say("ok"), finish()]])

    with caplog.at_level(logging.WARNING, logger="midge.client"):
        async with asyncio.timeout(5):
            await _run(client)

    [(delay, source)] = _waits(caplog)
    assert source == "backoff"
    assert 0 <= delay <= 0.01


async def test_a_hint_on_a_non_retryable_error_is_not_honoured() -> None:
    # `Retry-After` says how long to wait, never whether to try again. A 400
    # with one is still a 400.
    client = Client(retry_base_delay=0)
    provider = install_provider(client, [[_status_error(400, {"retry-after": "1"})]])

    assert isinstance((await _run(client))[-1], Error)
    assert provider.attempts == 1


async def test_abandoning_the_stream_mid_response_does_not_re_enter_the_body() -> None:
    # A consumer that stops iterating throws GeneratorExit in at the yield.
    # `AttemptManager.__exit__` swallows it and hands it to the retry predicate,
    # so if that predicate ever said "retry" the body would be re-entered and
    # yield during cleanup — the "async generator ignored GeneratorExit" error.
    client = Client(retry_base_delay=0)
    install(client, [[say("one"), say("two"), finish()]])

    # `stream` is annotated as the interface it means; `aclose` is the generator
    # underneath, which is what a consumer walking away actually triggers.
    stream = cast(AsyncGenerator[StreamEvent, None], client.stream(messages=USER, model="gpt-4o"))
    async for ev in stream:
        if isinstance(ev, TextDelta):
            break
    await stream.aclose()


# --- the shared cool-off --------------------------------------------------
#
# The limiter itself is the provider's and is tested in `test_providers_openai`.
# What is core is the plumbing: that a limit one request discovered is waited
# out by the next, capped, staggered, and logged.


def _cool_offs(caplog: pytest.LogCaptureFixture) -> list[float]:
    return [
        float(dict(p.split("=", 1) for p in m.split(" ")[1:])["delay"])
        for m in (r.getMessage() for r in caplog.records)
        if m.startswith("provider_cool_off ")
    ]


def _limited_client() -> tuple[Client, FakeProvider]:
    # `max_attempts=1` so the rejection is spent immediately and the next
    # request is the one doing the waiting, which is the case under test.
    client = Client(retry_base_delay=0, retry_max_delay=0.05, max_attempts=1)
    provider = install_provider(
        client,
        [
            [_status_error(429, {"retry-after": "3600"}, model="gpt-4o")],
            [say("second"), finish()],
        ],
    )
    provider.limiter = CoolOff()
    return client, provider


async def test_a_limit_one_request_hit_is_waited_out_by_the_next(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The point of sharing: the second request does not have to spend its own
    # 429 to learn the window is closed.
    client, provider = _limited_client()
    assert isinstance((await _run(client))[-1], Error)

    with caplog.at_level(logging.INFO, logger="midge.client"):
        done = (await _run(client))[-1]

    assert isinstance(done, Done)
    assert provider.attempts == 2
    assert len(_cool_offs(caplog)) == 1


async def test_the_hold_off_is_capped_by_the_ceiling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The server asked for an hour. Nobody waits an hour.
    client, _ = _limited_client()
    await _run(client)

    with caplog.at_level(logging.INFO, logger="midge.client"):
        async with asyncio.timeout(5):
            await _run(client)

    assert _cool_offs(caplog) == [0.05]


async def test_another_model_is_not_held_off(caplog: pytest.LogCaptureFixture) -> None:
    client, _ = _limited_client()
    await _run(client)

    with caplog.at_level(logging.INFO, logger="midge.client"):
        await _collect(client.stream(messages=USER, model="gpt-4o-mini"))

    assert _cool_offs(caplog) == []


async def test_a_provider_with_no_limiter_never_holds_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # `limiter = None` is a local server with no limits, and the whole path is
    # skipped rather than answered with zero.
    client = Client(retry_base_delay=0, max_attempts=1)
    provider = install_provider(client, [[_status_error(429, {"retry-after": "3600"})]])
    assert provider.limiter is None

    with caplog.at_level(logging.INFO, logger="midge.client"):
        await _run(client)

    assert _cool_offs(caplog) == []


async def test_the_release_is_staggered(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Everything parked behind one deadline waking on the same instant would
    # re-collide — the jitter problem, reintroduced at the release.
    # The spread is pinned rather than sampled: the log rounds to two decimals,
    # so a real draw below 0.005 would round back down onto the cap and fail a
    # test that is not about the draw. What is under test is that the spread is
    # added *on top of* the deadline — nobody wakes before the server said.
    spread: list[tuple[float, float]] = []

    def _widest(a: float, b: float) -> float:
        spread.append((a, b))
        return b

    monkeypatch.setattr(client_module.random, "uniform", _widest)

    client = Client(retry_base_delay=0.04, retry_max_delay=0.01, max_attempts=1)
    provider = install_provider(
        client,
        [
            [_status_error(429, {"retry-after": "3600"}, model="gpt-4o")],
            [say("second"), finish()],
        ],
    )
    provider.limiter = CoolOff()
    await _run(client)

    with caplog.at_level(logging.INFO, logger="midge.client"):
        await _run(client)

    assert _cool_offs(caplog) == [0.05]
    # Drawn across `[0, base_delay]`, so the stagger scales with the backoff
    # rather than being a second number nobody configured.
    assert spread == [(0, 0.04)]


# --- provider selection ---------------------------------------------------


def test_the_resolved_provider_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    # The base_url heuristic is a guess, so a misrouted request must not be a
    # mystery.
    with caplog.at_level(logging.INFO, logger="midge.client"):
        Client(api_key="k", base_url="http://localhost:11434/v1")
    assert any(
        "provider_selected name=openai-compatible" in r.getMessage() for r in caplog.records
    )


def test_an_explicit_provider_instance_is_used_as_is() -> None:
    provider = FakeProvider()
    assert Client(provider=provider).provider is provider


# --- end to end through the real adapter ----------------------------------
#
# Everything above fakes the transport. These run SDK-shaped chunks through the
# real `decode`, so a regression in the seam between the adapter and the state
# machine cannot hide behind the fake.


def _sdk_chunk(
    *, content: str | None = None, finish_reason: str | None = None, **extra: str
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=None, **extra)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=None
    )


def _sdk_usage_chunk(*, output: int) -> Any:
    return SimpleNamespace(
        choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=output)
    )


def _sdk_tool_chunk(*, index: int, id: str, name: str, arguments: str) -> Any:
    tcd = SimpleNamespace(
        index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments)
    )
    delta = SimpleNamespace(content=None, tool_calls=[tcd])
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=None)], usage=None
    )


def _real_provider_yielding(chunks: list[Any]) -> OpenAIProvider:
    provider = OpenAIProvider(api_key="test")

    async def create(**kwargs: Any) -> Any:
        async def gen() -> AsyncIterator[Any]:
            for c in chunks:
                yield c

        return gen()

    provider._client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return provider


async def test_real_adapter_text_reaches_the_state_machine() -> None:
    client = Client(
        provider=_real_provider_yielding(
            [
                _sdk_chunk(content="hel"),
                _sdk_chunk(content="lo"),
                _sdk_chunk(finish_reason="stop"),
            ]
        )
    )

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "hello"
    assert done.message.stop_reason == "stop"


async def test_real_adapter_tool_call_reaches_the_state_machine() -> None:
    client = Client(
        provider=_real_provider_yielding(
            [
                _sdk_tool_chunk(index=0, id="c1", name="read", arguments='{"path":'),
                _sdk_tool_chunk(index=0, id="c1", name="read", arguments='"a"}'),
                _sdk_chunk(finish_reason="tool_calls"),
            ]
        )
    )

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    tc = done.message.content[0]
    assert isinstance(tc, ToolCall)
    assert tc.arguments == {"path": "a"}
    assert done.message.stop_reason == "tool_use"


def _messages(caplog: pytest.LogCaptureFixture, event: str) -> list[str]:
    return [m for m in (r.getMessage() for r in caplog.records) if m.startswith(event + " ")]


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
async def test_a_reasoning_only_reply_is_logged_and_not_kept(
    field: str, caplog: pytest.LogCaptureFixture
) -> None:
    client = Client(
        provider=_real_provider_yielding(
            [
                _sdk_chunk(**{field: "let me "}),
                _sdk_chunk(**{field: "think"}),
                _sdk_chunk(finish_reason="stop"),
                _sdk_usage_chunk(output=56),
            ]
        )
    )

    with caplog.at_level(logging.DEBUG, logger="midge.client"):
        done = (await _run(client))[-1]

    assert isinstance(done, Done)
    assert done.message.content == []
    assert done.message.extra == {}
    [response] = _messages(caplog, "provider_response")
    assert "reasoning_chars=12" in response
    [empty] = _messages(caplog, "provider_response_no_visible_content")
    assert "output=56" in empty and "reasoning_chars=12" in empty
    assert "think" not in caplog.text


async def test_output_tokens_with_no_content_are_logged_without_reasoning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = Client(
        provider=_real_provider_yielding(
            [_sdk_chunk(finish_reason="stop"), _sdk_usage_chunk(output=56)]
        )
    )

    with caplog.at_level(logging.INFO, logger="midge.client"):
        await _run(client)

    [empty] = _messages(caplog, "provider_response_no_visible_content")
    assert "output=56" in empty and "reasoning_chars=0" in empty


async def test_reasoning_followed_by_an_answer_is_not_reported_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = Client(
        provider=_real_provider_yielding(
            [
                _sdk_chunk(reasoning="hmm"),
                _sdk_chunk(content="hello"),
                _sdk_chunk(finish_reason="stop"),
                _sdk_usage_chunk(output=5),
            ]
        )
    )

    with caplog.at_level(logging.DEBUG, logger="midge.client"):
        done = (await _run(client))[-1]

    assert isinstance(done, Done)
    assert [c.text for c in done.message.content if isinstance(c, TextContent)] == ["hello"]
    assert "reasoning_chars=3" in _messages(caplog, "provider_response")[0]
    assert _messages(caplog, "provider_response_no_visible_content") == []


# --- the model chooses the provider ---------------------------------------


async def test_an_unroutable_model_is_an_error_event_not_an_exception() -> None:
    """A consumer is already mid-stream by the time resolution happens.

    `StreamStart` has been yielded, so raising would surface as a broken
    generator rather than as the failure it is. Every other request failure
    arrives as `Error`, and this one does too.
    """
    registry = ModelRegistry(models={"fast": "a"}, providers={"a": ProviderConfig()})
    client = Client(provider=FakeProvider([]), registry=registry)

    events = await _collect(client.stream(messages=USER, model="not-registered"))

    assert isinstance(events[0], StreamStart)
    err = events[-1]
    assert isinstance(err, Error)
    assert err.message.stop_reason == "error"
    assert "not-registered" in (err.message.error_message or "")
    # It names what it would have accepted, the same way the RPC refusal does.
    assert "fast" in (err.message.error_message or "")


async def test_an_empty_registry_routes_every_model_to_the_clients_provider() -> None:
    # The compatibility guarantee: without a `[models]` table nothing changes.
    client = Client()
    install(client, [[say("hi"), finish()]])

    for model in ("gpt-4o", "something-else-entirely"):
        done = (await _collect(client.stream(messages=USER, model=model)))[-1]
        assert isinstance(done, Done), model
        install(client, [[say("hi"), finish()]])


async def test_reassigning_provider_after_construction_still_takes_effect() -> None:
    """Relied on throughout the suite, and worth pinning.

    `self.provider` is read at call time rather than captured, so a test (or a
    caller) that swaps it after building the Client is not silently talking to
    whatever was there first.
    """
    client = Client()
    install(client, [[say("swapped"), finish()]])

    done = (await _run(client))[-1]
    assert isinstance(done, Done)
    assert isinstance(done.message.content[0], TextContent)
    assert done.message.content[0].text == "swapped"


async def test_a_rejected_key_reaches_the_consumer_as_a_sentence() -> None:
    request = httpx.Request("POST", "http://x")
    unauthorized = openai.AuthenticationError(
        "Incorrect API key provided", response=httpx.Response(401, request=request), body=None
    )
    client = Client(retry_base_delay=0)
    install_provider(client, [[unauthorized]])

    last = (await _run(client))[-1]
    assert isinstance(last, Error)
    assert last.message.error_message is not None
    assert "rejected the API key" in last.message.error_message


# --- per-model request options --------------------------------------------


def _routed(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, ModelOptions]
) -> tuple[Client, FakeProvider]:
    """A client whose registry routes "m" to a fake, with `options` configured."""
    registry = ModelRegistry(models={"m": "a"}, providers={"a": ProviderConfig()}, options=options)
    provider = FakeProvider([[say("ok"), finish()]])
    monkeypatch.setattr(registry, "provider_for", lambda model: provider)
    return Client(provider=FakeProvider([]), registry=registry), provider


async def test_a_models_reasoning_effort_is_sent_with_its_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = _routed(monkeypatch, {"m": ModelOptions(reasoning_effort="low")})
    await _collect(client.stream(messages=USER, model="m"))
    assert provider.bodies[0]["reasoning_effort"] == "low"


async def test_no_reasoning_effort_is_sent_when_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = _routed(monkeypatch, {})
    await _collect(client.stream(messages=USER, model="m"))
    assert "reasoning_effort" not in provider.bodies[0]


async def test_an_explicit_reasoning_effort_beats_the_configured_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = _routed(monkeypatch, {"m": ModelOptions(reasoning_effort="low")})
    await _collect(client.stream(messages=USER, model="m", reasoning_effort="high"))
    assert provider.bodies[0]["reasoning_effort"] == "high"


async def test_a_models_max_output_tokens_is_sent_with_its_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = _routed(monkeypatch, {"m": ModelOptions(max_output_tokens=64)})
    await _collect(client.stream(messages=USER, model="m"))
    assert provider.bodies[0]["max_tokens"] == 64
    assert "reasoning_effort" not in provider.bodies[0]


async def test_an_explicit_max_output_tokens_beats_the_configured_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = _routed(monkeypatch, {"m": ModelOptions(max_output_tokens=64)})
    await _collect(client.stream(messages=USER, model="m", max_output_tokens=8))
    assert provider.bodies[0]["max_tokens"] == 8
