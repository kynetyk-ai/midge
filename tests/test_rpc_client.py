"""midge.rpc.client: the stdlib-only RPC client."""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import pytest

from midge.rpc.client import (
    SUPPORTED_PROTOCOLS,
    CommandError,
    MidgeClient,
    ProtocolError,
)
from tests.fake_openai import FakeOpenAI

pytestmark = pytest.mark.subprocess

TIMEOUT = 30.0


def _env(tmp_path: Path, fake: FakeOpenAI) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "MIDGE_"))}
    return base | {
         "OPENAI_BASE_URL": fake.base_url,
         "MIDGE_MODEL": "m",
         "HOME": str(tmp_path),
     }


def _cmd() -> list[str]:
    return [sys.executable, "-m", "midge", "--rpc", "--no-session"]


def test_the_client_reads_ready(tmp_path: Path) -> None:
    with FakeOpenAI([]) as fake, MidgeClient(
         _cmd(), cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT
     ) as client:
        assert client.protocol == 1
        assert isinstance(client.version, str) and client.version
        assert client.close() == 0


def test_get_state_matches_ready(tmp_path: Path) -> None:
    with FakeOpenAI([]) as fake, MidgeClient(
         _cmd(), cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT
     ) as client:
        state = client.get_state()
        assert state["protocol"] == client.protocol
        assert state["midge"] == client.version


def test_a_refused_command_raises(tmp_path: Path) -> None:
    with FakeOpenAI([]) as fake, MidgeClient(
         _cmd(), cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT
     ) as client:
        with pytest.raises(CommandError) as exc:
            client.abort()
        assert exc.value.error


def test_an_unknown_profile_raises(tmp_path: Path) -> None:
    with FakeOpenAI([]) as fake, MidgeClient(
         _cmd(), cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT
     ) as client, pytest.raises(CommandError):
        client.use_profile("no-such-profile")


def test_an_unsupported_protocol_is_refused(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text(
         "import json, sys\n"
         "print(json.dumps({'type': 'ready', 'protocol': 99, 'midge': '9.9'}), flush=True)\n"
         "sys.stdin.read()\n"
     )
    with pytest.raises(ProtocolError) as exc:
        MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT)
    assert "99" in str(exc.value)


def test_protocols_stay_in_step() -> None:
    from midge.rpc.server import PROTOCOL_VERSION
    assert PROTOCOL_VERSION in SUPPORTED_PROTOCOLS


def test_a_request_that_gets_no_answer_times_out(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text(
         "import json, sys, time\n"
         "print(json.dumps({'type': 'ready', 'protocol': 1, 'midge': 'x'}), flush=True)\n"
         "time.sleep(30)\n"
     )
    import pytest
    client = MidgeClient([sys.executable, str(stub)], timeout=1)
    try:
        with pytest.raises(TimeoutError):
            client.get_state()
    finally:
        client._proc.kill()


def test_a_server_that_does_not_send_ready_is_refused(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text(
        "import sys\n"
        "print('hello', flush=True)\n"
        "sys.stdin.read()\n"
    )
    with pytest.raises(ProtocolError, match="not JSON"):
        MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT)


def test_a_prompt_streams_the_answer(tmp_path: Path) -> None:
    with FakeOpenAI(["pong"]) as fake, MidgeClient(
        _cmd(), cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT,
    ) as client:
        frames = list(client.prompt("ping"))
    text = "".join(
        f["delta"] for f in frames if f["type"] == "assistant_text_delta"
    )
    assert text == "pong"
    assert frames[-1]["type"] == "agent_settled"


def test_a_second_process_resumes_the_session(tmp_path: Path) -> None:
    session_file = tmp_path / "s.jsonl"
    cmd = [sys.executable, "-m", "midge", "--rpc", "--session", str(session_file)]
    with FakeOpenAI(["first", "second"]) as fake:
        with MidgeClient(
            cmd, cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT,
        ) as client1:
            list(client1.prompt("remember 7341"))

        with MidgeClient(
            cmd, cwd=tmp_path, env=_env(tmp_path, fake), timeout=TIMEOUT,
        ) as client2:
            messages = client2.get_messages()
    found = [m for m in messages if isinstance(m.get("content", ""), str) and "remember 7341" in m["content"]]
    assert found


# ---- what comes back over the pipe is untrusted ----


def test_a_frame_over_the_limit_is_dropped_and_the_stream_recovers() -> None:
    from midge.rpc.client import _FrameTooLong, _read_frame

    stream = io.BytesIO(b"x" * 50 + b"\n" + b'{"ok": 1}\n')
    with pytest.raises(_FrameTooLong):
        _read_frame(stream, 10)
    assert _read_frame(stream, 10) == b'{"ok": 1}\n'


def test_a_frame_exactly_at_the_limit_is_kept() -> None:
    from midge.rpc.client import _read_frame

    assert _read_frame(io.BytesIO(b"y" * 10 + b"\n"), 10) == b"y" * 10 + b"\n"


def test_an_oversized_frame_mid_session_does_not_stop_the_client(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text(
        "import json, sys\n"
        "print(json.dumps({'type': 'ready', 'protocol': 1, 'midge': 'x'}), flush=True)\n"
        "cmd = json.loads(sys.stdin.readline())\n"
        "print('z' * 5000, flush=True)\n"
        "print(json.dumps({'type': 'response', 'command': 'prompt', 'success': True,"
        " 'id': cmd['id'], 'data': {'accepted': 'started'}}), flush=True)\n"
        "print(json.dumps({'type': 'agent_settled'}), flush=True)\n"
        "sys.stdin.read()\n"
    )
    with MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT, max_frame_bytes=1000) as client:
        frames = list(client.prompt("hi"))
    assert frames == [{"type": "agent_settled"}]


def test_an_oversized_ready_is_refused(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text("import sys\nsys.stdout.write('q' * 5000)\nsys.stdout.flush()\nsys.stdin.read()\n")
    with pytest.raises(ProtocolError, match="exceeds"):
        MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT, max_frame_bytes=1000)


def test_server_stderr_is_captured_with_control_characters_escaped(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text(
        "import json, sys\n"
        "sys.stderr.write('\\x1b]0;pwned\\x07\\x1b[31mred\\n'); sys.stderr.flush()\n"
        "print(json.dumps({'type': 'ready', 'protocol': 1, 'midge': 'x'}), flush=True)\n"
        "sys.stdin.read()\n"
    )
    with MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT) as client:
        deadline = time.monotonic() + TIMEOUT
        while not client.stderr_tail() and time.monotonic() < deadline:
            time.sleep(0.05)
        tail = client.stderr_tail()
    assert tail == ["\\x1b]0;pwned\\x07\\x1b[31mred"]
    assert not any("\x1b" in line for line in tail)


def test_a_server_that_dies_before_ready_reports_its_stderr(tmp_path: Path) -> None:
    stub = tmp_path / "stub.py"
    stub.write_text("import sys\nsys.stderr.write('config is broken\\n')\nsys.exit(2)\n")
    with pytest.raises(ProtocolError, match="config is broken"):
        MidgeClient([sys.executable, str(stub)], timeout=TIMEOUT)
