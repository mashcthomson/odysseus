"""Tests for the Claude subprocess adapter (M2-B4). Same two-tier structure
as test_codex_adapter.py: offline fakes always run, one live test is
opt-in (ODYSSEUS_LIVE_PROVIDER_TESTS=1) since it makes a real, non-free
external call.
"""
import asyncio
import os
import shutil

import pytest

from src.providers.claude_adapter import ClaudeAdapter
from src.providers.contracts import ProcessCrashError, ProviderMessage, StreamEventType


class _FakeStream:
    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._lines:
            raise StopAsyncIteration
        return self._lines.pop(0)

    async def read(self):
        return b""


class _FakeProc:
    def __init__(self, stdout_lines: list[bytes], returncode: int = 0):
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream([])
        self._returncode = returncode

    async def wait(self):
        return self._returncode

    def kill(self):
        pass


async def test_send_skips_thinking_blocks_and_parses_text(monkeypatch):
    lines = [
        b'{"type":"system","subtype":"init","tools":[]}\n',
        b'{"type":"assistant","message":{"content":[{"type":"thinking","thinking":""}]}}\n',
        b'{"type":"assistant","message":{"content":[{"type":"text","text":"hello"}]}}\n',
        b'{"type":"result","subtype":"success","is_error":false,"result":"hello","total_cost_usd":0.01}\n',
    ]

    async def fake_create_subprocess_exec(*argv, **kwargs):
        return _FakeProc(lines)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude")

    adapter = ClaudeAdapter()
    events = [
        event
        async for event in adapter.send([ProviderMessage(role="user", content="hi")])
    ]

    tokens = [e for e in events if e.type == StreamEventType.TOKEN]
    assert len(tokens) == 1
    assert tokens[0].text == "hello"
    assert events[-1].type == StreamEventType.DONE
    assert events[-1].data["cost_usd"] == 0.01


async def test_send_maps_error_result_to_error_event(monkeypatch):
    lines = [
        b'{"type":"result","subtype":"error_max_turns","is_error":true,"result":"boom"}\n',
    ]

    async def fake_create_subprocess_exec(*argv, **kwargs):
        return _FakeProc(lines)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude")

    adapter = ClaudeAdapter()
    events = [
        event
        async for event in adapter.send([ProviderMessage(role="user", content="hi")])
    ]
    assert events[-1].type == StreamEventType.ERROR
    assert events[-1].text == "boom"


async def test_send_raises_process_crash_error_on_nonzero_exit(monkeypatch):
    async def fake_create_subprocess_exec(*argv, **kwargs):
        proc = _FakeProc([])
        proc._returncode = 1
        proc.stderr = _FakeStream([b"boom\n"])
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude")

    adapter = ClaudeAdapter()
    with pytest.raises(ProcessCrashError):
        async for _ in adapter.send([ProviderMessage(role="user", content="hi")]):
            pass


async def test_health_check_reports_missing_binary(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    adapter = ClaudeAdapter()
    result = await adapter.health_check()
    assert not result.ok


@pytest.mark.skipif(
    os.environ.get("ODYSSEUS_LIVE_PROVIDER_TESTS") != "1" or not shutil.which("claude"),
    reason="opt-in live test with a real cost: set ODYSSEUS_LIVE_PROVIDER_TESTS=1 "
    "with a real, authenticated claude CLI",
)
async def test_live_claude_round_trip():
    adapter = ClaudeAdapter()
    events = [
        event
        async for event in adapter.send(
            [ProviderMessage(role="user", content="Say exactly: hello")]
        )
    ]
    tokens = "".join(e.text for e in events if e.type == StreamEventType.TOKEN)
    assert "hello" in tokens.lower()
    assert events[-1].type == StreamEventType.DONE
