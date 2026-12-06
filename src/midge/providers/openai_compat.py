"""The OpenAI chat-completions wire format, registered as `openai-compatible`.

ollama, vLLM, LM Studio and llama.cpp all speak this format; what differs is
what they tolerate, and that is expressed as `Capabilities` rather than as a
second copy of the encoder. OpenAI itself is `openai`, the Responses adapter,
which inherits this class's error handling.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import openai

from midge.messages import (
    AssistantMessage,
    ImageContent,
    Message,
    StopReason,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from midge.providers.base import (
    Capabilities,
    Delta,
    RateLimiter,
    ToolCallFragment,
    register,
)

_logger = logging.getLogger(__name__)

_FINISH_REASON_TO_STOP_REASON: dict[str, StopReason] = {
    "stop": "stop",
    "tool_calls": "tool_use",
    "length": "length",
    "content_filter": "error",
}


def _positive_float(raw: str | None) -> float | None:
    """A header value as a number, or None if it is absent or not one.

    Zero and negatives are "not one": a server telling us to wait no time at
    all is either confused or reporting a deadline that has already passed, and
    the honest response to both is to fall back to the jittered backoff rather
    than to retry instantly.
    """
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _seconds_until(raw: str) -> float | None:
    """`Retry-After` in its other legal form, an RFC 7231 date."""
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    delta = (when - datetime.now(UTC)).total_seconds()
    return delta if delta > 0 else None


def _retry_after(exc: BaseException) -> float | None:
    """Read the wait the server asked for off the response headers.

    `APIConnectionError` never gets this far — it has no response, because
    nothing answered.
    """
    if not isinstance(exc, openai.APIStatusError):
        return None
    headers = exc.response.headers

    # OpenAI sends both; the millisecond one is what its own SDK prefers, since
    # `Retry-After: 1` is a whole second rounded up from 200ms.
    ms = _positive_float(headers.get("retry-after-ms"))
    if ms is not None:
        return ms / 1000

    raw = headers.get("retry-after")
    if raw is None:
        return None
    seconds = _positive_float(raw)
    if seconds is not None:
        return seconds
    return _seconds_until(raw)


class CoolOff:
    """Hold everything back until a limit the server reported has passed.

    Without this, N concurrent sub-agents each spend a request discovering the
    same 429: the first one learns the window is closed and waits, and the rest
    fire into the closed window anyway, each earning its own rejection and each
    making the limit worse. One rejection is enough for all of them.

    Keyed by model, because that is OpenAI's own unit — a 429 on `gpt-4o` says
    nothing about `gpt-4o-mini`, and parking both would be a self-inflicted
    outage on a model that was never limited.

    Deadlines are on the event loop's monotonic clock, so a system clock change
    cannot strand a request. Purely reactive: `observe` is where reading
    `x-ratelimit-remaining-*` off a success would go, and adding it changes
    nothing outside this file.
    """

    def __init__(self) -> None:
        self._until: dict[str, float] = {}

    def _now(self) -> float:
        return asyncio.get_running_loop().time()

    def wait_for(self, model: str) -> float:
        until = self._until.get(model)
        if until is None:
            return 0.0
        return max(0.0, until - self._now())

    def observe(self, response: Any) -> None:
        return None

    def penalize(self, exc: BaseException) -> None:
        # Only a wait the server actually named. Guessing one from a bare 429
        # would park every other model's traffic on no evidence.
        if not isinstance(exc, openai.APIStatusError) or exc.status_code != 429:
            return
        delay = _retry_after(exc)
        if delay is None:
            return
        model = _requested_model(exc)
        if model is None:
            return
        # The longest deadline wins: a later 429 asking for less does not
        # release requests an earlier one already parked.
        until = self._now() + delay
        self._until[model] = max(self._until.get(model, 0.0), until)


def _requested_model(exc: openai.APIStatusError) -> str | None:
    """Which model the rejected request was for, read back off its own body."""
    content = exc.response.request.content
    if not content:
        return None
    try:
        model = json.loads(content).get("model")
    except (ValueError, AttributeError):
        return None
    return model if isinstance(model, str) else None


# --- request encoding -----------------------------------------------------

_CACHE_KEY_MAX = 64


def cache_fields(session_id: str | None, retention: str | None) -> dict[str, Any]:
    """OpenAI's prompt-cache fields: a routing key per session, and retention."""
    fields: dict[str, Any] = {}
    if session_id:
        fields["prompt_cache_key"] = _cache_key(session_id)
    if retention:
        fields["prompt_cache_retention"] = retention
    return fields


def _cache_key(session_id: str) -> str:
    # OpenAI caps the key at 64 characters. A plain cut would give every nested
    # sub-agent under one long id the same key, so the tail is a hash instead.
    if len(session_id) <= _CACHE_KEY_MAX:
        return session_id
    digest = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    return f"{session_id[: _CACHE_KEY_MAX - len(digest) - 1]}-{digest}"


def _user_content(blocks: list[TextContent | ImageContent]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for b in blocks:
        if isinstance(b, TextContent):
            parts.append({"type": "text", "text": b.text})
        else:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{b.mime_type};base64,{b.data}"},
                }
            )
    return parts


def _user(m: UserMessage) -> dict[str, Any]:
    if isinstance(m.content, str):
        return {"role": "user", "content": m.content}
    return {"role": "user", "content": _user_content(m.content)}


def _assistant(m: AssistantMessage) -> dict[str, Any]:
    text_parts = [c.text for c in m.content if isinstance(c, TextContent)]
    tool_calls = [c for c in m.content if isinstance(c, ToolCall)]

    text = "".join(text_parts) if text_parts else None
    out: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in tool_calls
        ]
    return out


def _tool_result(m: ToolResultMessage) -> dict[str, Any]:
    text = "".join(c.text for c in m.content if isinstance(c, TextContent))
    if any(isinstance(c, ImageContent) for c in m.content):
        # `ToolResultResult.content` permits images, but the tool role carries
        # text only. Dropping them silently loses a hook's output with no trace.
        _logger.warning("tool_result_image_dropped tool=%s id=%s", m.tool_name, m.tool_call_id)
    return {"role": "tool", "tool_call_id": m.tool_call_id, "content": text}


def encode_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Render already-repaired history into chat-completions messages.

    Repair — dropping failed assistant turns and orphaned tool results — is
    `messages.repair_history`, because it is a fact about midge's history rather
    than about this wire format.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, UserMessage):
            out.append(_user(m))
        elif isinstance(m, AssistantMessage):
            out.append(_assistant(m))
        else:
            out.append(_tool_result(m))
    return out


def encode_body(
    *,
    messages: list[Message],
    model: str,
    tools: list[dict[str, Any]] | None,
    system: str | None,
    stream_usage: bool,
    max_output_tokens: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build the whole request body. Free of any client, so a test can call it."""
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})
    wire.extend(encode_messages(messages))

    body: dict[str, Any] = {
        "model": model,
        "messages": wire,
        "stream": True,
        **kwargs,
    }
    if max_output_tokens is not None:
        # OpenAI deprecated `max_tokens` for `max_completion_tokens`, but Ollama
        # and LM Studio read only `max_tokens`, and OpenAI itself goes through
        # the Responses adapter.
        body["max_tokens"] = max_output_tokens
    if stream_usage:
        body.setdefault("stream_options", {"include_usage": True})
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    return body


# --- response decoding ----------------------------------------------------


def _to_usage(raw: Any) -> Usage | None:
    """Map the usage block, tolerating servers that omit fields."""
    if raw is None:
        return None
    details = getattr(raw, "prompt_tokens_details", None)
    return Usage(
        input=getattr(raw, "prompt_tokens", 0) or 0,
        output=getattr(raw, "completion_tokens", 0) or 0,
        cached=getattr(details, "cached_tokens", 0) or 0,
    )


class OpenAIProvider:
    def __init__(
        self,
        *,
        name: str = "openai",
        capabilities: Capabilities | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.name = name
        self.capabilities = capabilities or Capabilities()
        # Per provider instance, and `ModelRegistry` caches those — so the
        # parent and every sub-agent routed here share one deadline.
        self.limiter: RateLimiter | None = CoolOff()
        key = api_key or os.getenv("OPENAI_API_KEY")
        # A key is required exactly when the requests go to OpenAI itself; a
        # local or compatible server may need none, and cannot be asked.
        self._needs_key_but_has_none = not key and (
            base_url is None or "api.openai.com" in base_url
        )
        # Other chat-completions servers may reject fields they do not know.
        self._sends_cache_fields = base_url is None or (
            urlparse(base_url).hostname == "api.openai.com"
        )
        self._client = openai.AsyncOpenAI(
            # A local server needs no credential but the SDK insists on one.
            api_key=key or "not-needed",
            base_url=base_url,
            # The SDK's own backoff sleep ignores cancellation, so Ctrl+C during
            # a retry would do nothing. `Client` owns the sleep instead.
            max_retries=0,
        )

    def encode(
        self,
        *,
        messages: list[Message],
        model: str,
        tools: list[dict[str, Any]] | None,
        system: str | None,
        session_id: str | None = None,
        cache_retention: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._sends_cache_fields:
            kwargs = {**cache_fields(session_id, cache_retention), **kwargs}
        return encode_body(
            messages=messages,
            model=model,
            tools=tools,
            system=system,
            stream_usage=self.capabilities.stream_usage,
            **kwargs,
        )

    def open(self, body: dict[str, Any]) -> Any:
        return self._client.chat.completions.create(**body)

    def decode(self, chunk: Any) -> Delta:
        # Usage rides a final chunk whose `choices` is empty, so it is read
        # before the choices are looked at rather than after.
        usage = _to_usage(getattr(chunk, "usage", None))
        if not chunk.choices:
            return Delta(usage=usage)

        choice = chunk.choices[0]
        delta = choice.delta

        fragments: list[ToolCallFragment] = []
        for tcd in delta.tool_calls or ():
            fn = tcd.function
            fragments.append(
                ToolCallFragment(
                    index=tcd.index,
                    id=tcd.id,
                    name=fn.name if fn else None,
                    arguments=(fn.arguments if fn and fn.arguments else ""),
                )
            )

        stop: StopReason | None = None
        if choice.finish_reason:
            stop = _FINISH_REASON_TO_STOP_REASON.get(choice.finish_reason, "stop")

        # Not part of the chat-completions schema: ollama sends `reasoning`,
        # vLLM and others `reasoning_content`.
        reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)

        return Delta(
            text=delta.content or "",
            reasoning=reasoning if isinstance(reasoning, str) else "",
            tool_calls=tuple(fragments),
            stop_reason=stop,
            usage=usage,
        )

    def is_retryable(self, exc: BaseException) -> bool:
        """Rate limits, server faults and transport problems are worth retrying.

        Everything else — auth, bad request, model not found — fails the same
        way on every attempt.
        """
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code == 429 or exc.status_code >= 500
        # APITimeoutError subclasses APIConnectionError.
        return isinstance(exc, openai.APIConnectionError)

    def retry_after(self, exc: BaseException) -> float | None:
        return _retry_after(exc)

    def describe(self, exc: BaseException) -> str | None:
        if isinstance(exc, openai.AuthenticationError):
            return (
                f"{self.name} rejected the API key (401). Check OPENAI_API_KEY — or, for "
                "a provider in [providers.*], the variable its api_key_env names."
            )
        return None

    def credential_problem(self) -> str | None:
        if not self._needs_key_but_has_none:
            return None
        return (
            f"No API key for {self.name}: set OPENAI_API_KEY, or point [provider] "
            "base_url at a server that needs none. The first request will be refused."
        )


# `capabilities=None` rather than a hardcoded default, so an operator can
# override what the adapter declares. That is how `include_usage` reaches here:
# a server that does not support `stream_options` rejects the whole turn with a
# 400 rather than ignoring the field, and there has to be a fix for that which
# does not require editing code.
register(
    "openai-compatible",
    # `stream_usage` stays on: it works on current ollama and vLLM, and the
    # override exists for the servers where it does not. Turning it off by
    # default would silently lose token counts on every local run.
    lambda capabilities=None, **kw: OpenAIProvider(
        name="openai-compatible",
        capabilities=capabilities or Capabilities(stream_usage=True),
        **kw,
    ),
)


__all__ = ["OpenAIProvider", "cache_fields", "encode_body", "encode_messages"]
