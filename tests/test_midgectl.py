"""The e2e driver's frame parsing, which needs no container."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "midgectl", Path(__file__).resolve().parent.parent / "e2e" / "midgectl.py"
)
assert _spec is not None and _spec.loader is not None
midgectl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(midgectl)


def test_a_partial_line_is_left_for_the_next_read() -> None:
    raw = b'{"type":"ready"}\n{"type":"assistant_text_del'
    frames, consumed = midgectl.split_frames(raw)
    assert frames == [{"type": "ready"}]
    assert consumed == len(b'{"type":"ready"}\n')

    rest = raw[consumed:] + b'ta","delta":"hi"}\n'
    frames, consumed = midgectl.split_frames(rest)
    assert frames == [{"type": "assistant_text_delta", "delta": "hi"}]
    assert consumed == len(rest)


def test_a_cut_inside_a_multibyte_character_does_not_raise() -> None:
    line = json.dumps({"type": "tool_result", "content": "café"}, ensure_ascii=False) + "\n"
    encoded = line.encode()
    cut = encoded.index("é".encode()) + 1
    frames, consumed = midgectl.split_frames(encoded[:cut])
    assert (frames, consumed) == ([], 0)
    frames, _ = midgectl.split_frames(encoded)
    assert frames == [{"type": "tool_result", "content": "café"}]


def test_a_line_separator_inside_a_string_does_not_split_the_frame() -> None:
    line = json.dumps({"type": "tool_result", "content": "a\u2028b"}, ensure_ascii=False)
    frames, _ = midgectl.split_frames((line + "\n").encode())
    assert frames == [{"type": "tool_result", "content": "a\u2028b"}]


def test_a_non_json_line_is_kept_as_a_string() -> None:
    frames, _ = midgectl.split_frames(b"Traceback (most recent call last):\n\n")
    assert frames == ["Traceback (most recent call last):"]


def test_until_matches_the_frame_type_not_its_text() -> None:
    mention = {"type": "tool_result", "content": "wait for agent_settled"}
    assert not midgectl.matches(mention, "agent_settled")
    assert midgectl.matches({"type": "agent_settled"}, "agent_settled")
    assert not midgectl.matches("agent_settled", "agent_settled")


def test_a_call_waits_for_its_own_response() -> None:
    done = midgectl.response_to("h1")
    assert done({"type": "response", "id": "h1", "success": True})
    assert not done({"type": "response", "id": "h2", "success": True})
    assert not done({"type": "tool_result", "content": '"h1"'})
