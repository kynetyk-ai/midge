"""The streaming loop: one state machine, any provider.

`Client` owns everything that is the same whatever you are talking to — the
retry policy, assembling a partial `AssistantMessage`, tracking content indices,
buffering tool-call arguments, and emitting the `StreamEvent` taxonomy the rest
of midge consumes.

Wire formats live in `midge.providers`. The seam is `Delta`: a provider turns
its own chunks into one, and this module never sees a vendor type.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from midge import providers
from midge.logs import payload
from midge.messages import (
    AssistantMessage,
    Message,
    StopReason,
    TextContent,
    ToolCall,
    repair_history,
)

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StreamStart:
    partial: AssistantMessage
    type: Literal["start"] = "start"


@dataclass(slots=True)
class TextStart:
    content_index: int
    partial: AssistantMessage
    type: Literal["text_start"] = "text_start"


@dataclass(slots=True)
class TextDelta:
    content_index: int
    delta: str
    partial: AssistantMessage
    type: Literal["text_delta"] = "text_delta"


@dataclass(slots=True)
class TextEnd:
    content_index: int
    content: str
    partial: AssistantMessage
    type: Literal["text_end"] = "text_end"


@dataclass(slots=True)
class ToolCallStart:
    content_index: int
    partial: AssistantMessage
    type: Literal["toolcall_start"] = "toolcall_start"


@dataclass(slots=True)
class ToolCallDelta:
    content_index: int
    delta: str
    partial: AssistantMessage
    type: Literal["toolcall_delta"] = "toolcall_delta"


@dataclass(slots=True)
class ToolCallEnd:
    content_index: int
    tool_call: ToolCall
    partial: AssistantMessage
    type: Literal["toolcall_end"] = "toolcall_end"


@dataclass(slots=True)
class Done:
    message: AssistantMessage
    type: Literal["done"] = "done"


@dataclass(slots=True)
class Error:
    message: AssistantMessage
    type: Literal["error"] = "error"


StreamEvent = (
    StreamStart
    | TextStart
    | TextDelta
    | TextEnd
    | ToolCallStart
    | ToolCallDelta
    | ToolCallEnd
    | Done
    | Error
)


class Client:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 60.0,
        provider: str | providers.Provider | None = None,
        capabilities: providers.Capabilities | None = None,
        registry: providers.ModelRegistry | None = None,
        cache_retention: str | None = None,
    ) -> None:
        if isinstance(provider, str) or provider is None:
            name = providers.resolve(provider=provider, base_url=base_url)
            self.provider = providers.get(name)(
                api_key=api_key, base_url=base_url, capabilities=capabilities
            )
            # The base_url heuristic in `resolve` is a guess, so which provider
            # it landed on has to be visible or a misrouted request is a mystery.
            _logger.info("provider_selected name=%s", self.provider.name)
        else:
            self.provider = provider
        # An empty registry means permissive: every model goes to the single
        # provider above, which is what makes this additive — without a
        # `[models]` table nothing behaves differently than it did before.
        self.registry = registry or providers.ModelRegistry(models={}, providers={})
        self._max_attempts = max(1, max_attempts)
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self.cache_retention = cache_retention

    async def _hold_off(self, provider: providers.Provider, model: str) -> None:
        """Wait out a limit another request already discovered.

        The provider says how long; the ceiling, the stagger and the log are
        here, because they are the same mechanics whatever the vendor.
        """
        limiter = provider.limiter
        if limiter is None:
            return
        delay = min(limiter.wait_for(model), self._retry_max_delay)
        if delay <= 0:
            return
        # Everything parked behind one deadline would otherwise resume on the
        # same instant and re-collide — the problem the jittered backoff exists
        # to solve, reintroduced at the release. Spread on top of the deadline
        # rather than inside it, so nobody wakes before the server said.
        delay += random.uniform(0, self._retry_base_delay)
        _logger.info(
            "provider_cool_off provider=%s model=%s delay=%.2f",
            provider.name,
            model,
            delay,
        )
        await asyncio.sleep(delay)

    async def stream(
        self,
        *,
        messages: list[Message],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        partial = AssistantMessage(model=model)
        yield StreamStart(partial=partial)

        # The model chooses the provider, per call — `Agent.model` is mutable, a
        # hook can override it, and a sub-agent runs its own model against this
        # same Client. `self.provider` is read here rather than captured, so
        # reassigning it after construction still takes effect.
        #
        # An unroutable model is reported as an Error event rather than raised:
        # by here a consumer is already mid-stream, and every other request
        # failure arrives that way.
        try:
            provider = self.registry.provider_for(model) if self.registry else self.provider
        except providers.UnknownModel as e:
            _logger.warning("model_unroutable model=%s", model)
            partial.stop_reason = "error"
            partial.error_message = f"{type(e).__name__}: {e}"
            yield Error(message=partial)
            return

        # A caller's explicit value wins over the model's configured default.
        if self.registry is not None:
            options = self.registry.options_for(model)
            if options.reasoning_effort is not None:
                kwargs.setdefault("reasoning_effort", options.reasoning_effort)
            if options.max_output_tokens is not None:
                kwargs.setdefault("max_output_tokens", options.max_output_tokens)

        # Repaired here, once, so a provider's encoder never has to know which
        # turns are coherent — that is a fact about midge's history.
        body = provider.encode(
            messages=repair_history(messages),
            model=model,
            tools=tools,
            system=system,
            session_id=session_id,
            cache_retention=self.cache_retention,
            **kwargs,
        )

        _logger.debug(
            # Every argument here is O(1) — `payload` defers the expensive part,
            # but a plain argument is evaluated whether or not DEBUG is on.
            "provider_request provider=%s model=%s tools=%d body=%s",
            provider.name,
            model,
            len(tools or ()),
            payload(body),
        )

        # A hint from the server wins, because it knows when its window resets
        # and we are guessing. The fallback is full jitter — a random point in
        # `[0, base * 2**n]` rather than the endpoint — so the N sub-agents
        # sharing this client do not wake together and collide again.
        backoff = wait_random_exponential(
            multiplier=self._retry_base_delay, max=self._retry_max_delay
        )
        # Recorded rather than recomputed in the log: the date form of
        # `Retry-After` is time-dependent, so asking twice can answer twice.
        wait_source = "backoff"

        def choose_wait(rs: RetryCallState) -> float:
            nonlocal wait_source
            exc = rs.outcome.exception() if rs.outcome else None
            hint = provider.retry_after(exc) if exc is not None else None
            if hint is None:
                wait_source = "backoff"
                return backoff(rs)
            wait_source = "header"
            return min(hint, self._retry_max_delay)

        def log_retry(rs: RetryCallState) -> None:
            _logger.warning(
                "provider_retry model=%s attempt=%d/%d delay=%.2f source=%s error=%s",
                model,
                rs.attempt_number,
                self._max_attempts,
                rs.upcoming_sleep,
                wait_source,
                type(rs.outcome.exception()).__name__ if rs.outcome else "none",
            )

        retryer = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=choose_wait,
            # Once a content event is out the consumer has already seen part of
            # this response, and a restart would duplicate it. `partial.content`
            # is read live from the enclosing scope.
            #
            # This predicate is also the only thing standing between a cancelled
            # or abandoned stream and a re-entered body: `AttemptManager.__exit__`
            # swallows whatever was raised and hands it here, and re-entering
            # after a `GeneratorExit` would yield during cleanup. Neither it nor
            # `CancelledError` is retryable, so tenacity re-raises instead.
            retry=retry_if_exception(
                lambda e: not partial.content and provider.is_retryable(e)
            ),
            reraise=True,
            before_sleep=log_retry,
        )

        try:
            async for att in retryer:
                with att:
                    # Each append is immediately followed by its start event, so
                    # a retry always resumes from an empty message. `partial`
                    # itself is never rebound: consumers hold the reference
                    # handed out by StreamStart.
                    assert not partial.content
                    text_index: int | None = None
                    tool_idx_map: dict[int, int] = {}
                    tool_arg_buffers: dict[int, str] = {}
                    stop_reason: StopReason | None = None
                    reasoning_chars = 0
                    partial.usage = None

                    try:
                        await self._hold_off(provider, model)
                        stream = await provider.open(body)
                        if provider.limiter is not None:
                            provider.limiter.observe(stream)

                        async for chunk in stream:
                            ev = provider.decode(chunk)

                            if ev.usage is not None:
                                partial.usage = ev.usage
                            if ev.extra:
                                partial.extra.update(ev.extra)
                            reasoning_chars += len(ev.reasoning)

                            if ev.text:
                                if text_index is None:
                                    partial.content.append(TextContent(text=""))
                                    text_index = len(partial.content) - 1
                                    yield TextStart(content_index=text_index, partial=partial)
                                text_block = partial.content[text_index]
                                assert isinstance(text_block, TextContent)
                                text_block.text += ev.text
                                yield TextDelta(
                                    content_index=text_index,
                                    delta=ev.text,
                                    partial=partial,
                                )

                            for frag in ev.tool_calls:
                                idx = frag.index
                                if idx not in tool_idx_map:
                                    tool_arg_buffers[idx] = ""
                                    partial.content.append(
                                        ToolCall(
                                            id=frag.id or f"call_{idx}",
                                            name=frag.name or "",
                                            arguments={},
                                        )
                                    )
                                    content_idx = len(partial.content) - 1
                                    tool_idx_map[idx] = content_idx
                                    yield ToolCallStart(content_index=content_idx, partial=partial)

                                if frag.arguments:
                                    tool_arg_buffers[idx] += frag.arguments
                                    yield ToolCallDelta(
                                        content_index=tool_idx_map[idx],
                                        delta=frag.arguments,
                                        partial=partial,
                                    )

                            if ev.stop_reason is not None:
                                stop_reason = ev.stop_reason

                        if text_index is not None:
                            text_block = partial.content[text_index]
                            assert isinstance(text_block, TextContent)
                            yield TextEnd(
                                content_index=text_index,
                                content=text_block.text,
                                partial=partial,
                            )

                        for idx, content_idx in tool_idx_map.items():
                            tc = partial.content[content_idx]
                            assert isinstance(tc, ToolCall)
                            buf = tool_arg_buffers[idx]
                            try:
                                tc.arguments = json.loads(buf) if buf else {}
                            except json.JSONDecodeError as e:
                                tc.arguments = {}
                                tc.arguments_error = str(e)
                                _logger.warning(
                                    "tool_call_args_unparseable tool=%s id=%s error=%s buf=%.200r",
                                    tc.name,
                                    tc.id,
                                    e,
                                    buf,
                                )
                            yield ToolCallEnd(
                                content_index=content_idx,
                                tool_call=tc,
                                partial=partial,
                            )

                        # A provider that never sent one still finished; treating
                        # that as `stop` matches what every server without an
                        # explicit reason means by closing the stream.
                        partial.stop_reason = stop_reason or "stop"
                        _logger.debug(
                            "provider_response provider=%s model=%s stop=%s blocks=%d "
                            "reasoning_chars=%d attempt=%d",
                            provider.name,
                            model,
                            partial.stop_reason,
                            len(partial.content),
                            reasoning_chars,
                            att.retry_state.attempt_number,
                        )
                        output = partial.usage.output if partial.usage else 0
                        if not partial.content and (output or reasoning_chars):
                            # A thinking model that never got to the answer
                            # otherwise looks the same as one that sent nothing.
                            _logger.info(
                                "provider_response_no_visible_content model=%s stop=%s "
                                "output=%d reasoning_chars=%d",
                                model,
                                partial.stop_reason,
                                output,
                                reasoning_chars,
                            )
                        if partial.usage is not None:
                            u = partial.usage
                            _logger.info(
                                "provider_usage model=%s input=%d output=%d cached=%d",
                                model,
                                u.input,
                                u.output,
                                u.cached,
                            )
                        if att.retry_state.attempt_number > 1:
                            _logger.info(
                                "provider_recovered model=%s attempts=%d",
                                model,
                                att.retry_state.attempt_number,
                            )
                        yield Done(message=partial)
                        return

                    except asyncio.CancelledError:
                        # Reported here, inside the attempt, because only a
                        # cancel with a request in flight has anything to report.
                        # One during the backoff sleep lands below instead, and
                        # deliberately emits nothing.
                        _logger.info(
                            "provider_stream_cancelled model=%s blocks=%d",
                            model,
                            len(partial.content),
                        )
                        partial.stop_reason = "aborted"
                        partial.error_message = "cancelled"
                        yield Error(message=partial)
                        raise

                    except Exception as e:
                        # Here rather than in the retry path, so a rejection on
                        # the *last* attempt still parks the other children —
                        # this request is done, theirs are not.
                        if provider.limiter is not None:
                            provider.limiter.penalize(e)
                        raise

        except Exception as e:
            # Retries exhausted, not retryable, or the stream dropped after
            # content escaped — `reraise=True` brings all three here.
            #
            # `str(e)` is all the caller gets; without this the type and
            # traceback are gone and there is nowhere else to look.
            _logger.exception("provider_stream_failed model=%s", model)
            partial.stop_reason = "error"
            partial.error_message = provider.describe(e) or f"{type(e).__name__}: {e}"
            yield Error(message=partial)
            return
