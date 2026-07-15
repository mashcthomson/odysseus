"""Tests for the Codex subprocess adapter (M2-B3).

Two tiers, matching this project's minimal-test-first convention:
- Offline tests fake the subprocess, always run, cover the parsing/error
  paths.
- One live test drives the real `codex` binary end-to-end. Opt-in only
  (ODYSSEUS_LIVE_PROVIDER_TESTS=1) since it makes a real external call —
  skips cleanly everywhere else, matching the tilla repo's TILLA_LIVE_E2E
  convention.
"""
import asyncio
import os
import shutil

import pytest

from src.providers.codex_adapter import CodexAdapter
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


async def test_send_parses_agent_message_and_turn_completed(monkeypatch):
    lines = [
        b'{"type":"thread.started","thread_id":"t1"}\n',
        b'{"type":"turn.started"}\n',
        b'{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"hi there"}}\n',
        b'{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}\n',
    ]

    async def fake_create_subprocess_exec(*argv, **kwargs):
        return _FakeProc(lines)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex")

    adapter = CodexAdapter()
    events = [
        event
        async for event in adapter.send([ProviderMessage(role="user", content="hi")])
    ]

    tokens = [e for e in events if e.type == StreamEventType.TOKEN]
    assert tokens[0].text == "hi there"
    assert events[-1].type == StreamEventType.DONE


async def test_send_raises_process_crash_error_on_nonzero_exit(monkeypatch):
    lines = [b'{"type":"thread.started","thread_id":"t1"}\n']

    async def fake_create_subprocess_exec(*argv, **kwargs):
        proc = _FakeProc(lines, returncode=1)
        proc.stderr = _FakeStream([b"boom\n"])
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex")

    adapter = CodexAdapter()
    with pytest.raises(ProcessCrashError):
        async for _ in adapter.send([ProviderMessage(role="user", content="hi")]):
            pass


async def test_health_check_reports_missing_binary(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    adapter = CodexAdapter()
    result = await adapter.health_check()
    assert not result.ok


@pytest.mark.skipif(
    os.environ.get("ODYSSEUS_LIVE_PROVIDER_TESTS") != "1" or not shutil.which("codex"),
    reason="opt-in live test: set ODYSSEUS_LIVE_PROVIDER_TESTS=1 with a real, authenticated codex CLI",
)
async def test_live_codex_round_trip():
    adapter = CodexAdapter(reasoning_effort="low")
    events = [
        event
        async for event in adapter.send(
            [ProviderMessage(role="user", content="Say exactly: hello")]
        )
    ]
    tokens = "".join(e.text for e in events if e.type == StreamEventType.TOKEN)
    assert "hello" in tokens.lower()
    assert events[-1].type == StreamEventType.DONE
