from __future__ import annotations

import sys
import types

import pytest

from integrations.tilla_agent import voice as tilla_voice
from src.chat_handler import ChatHandler


@pytest.fixture(autouse=True)
def isolated_tilla_home(tmp_path, monkeypatch):
    """Keep the speaker gate disabled here even after real enrollment exists."""
    monkeypatch.setenv("TILLA_HOME", str(tmp_path / "tilla-home"))


class FakeSTT:
    def __init__(self, transcript: str = "", available: bool = True):
        self.available = available
        self.transcript = transcript

    def transcribe(self, audio_bytes: bytes) -> str | None:
        return self.transcript


class FakeTTS:
    def __init__(self, available: bool = True):
        self.available = available
        self.spoken = []

    def synthesize(self, text: str, use_cache: bool = True) -> bytes | None:
        self.spoken.append((text, use_cache))
        return b"audio:" + text.encode()


def test_parse_spoken_tilla_command_accepts_voice_prefixes():
    assert tilla_voice.parse_spoken_tilla_command("tilla fix tests") == "fix tests"
    assert tilla_voice.parse_spoken_tilla_command("Tilla, summarize") == "summarize"
    assert tilla_voice.parse_spoken_tilla_command("/tilla repair lint") == "repair lint"
    assert tilla_voice.parse_spoken_tilla_command("please tilla no") is None


def test_voice_glue_noops_when_stt_absent():
    result = tilla_voice.run_tilla_voice_command(
        b"voice",
        stt_service=FakeSTT(available=False),
        tts_service=FakeTTS(),
        command_runner=lambda task: f"ran {task}",
    )

    assert result is None
    assert not tilla_voice.tilla_voice_available(
        stt_service=FakeSTT(available=False),
        tts_service=FakeTTS(),
    )


def test_voice_glue_dispatches_and_speaks_with_fakes():
    tts = FakeTTS()
    result = tilla_voice.run_tilla_voice_command(
        b"voice",
        stt_service=FakeSTT("tilla write docs"),
        tts_service=tts,
        command_runner=lambda task: f"ran {task}",
    )

    assert result == tilla_voice.TillaVoiceResult(
        transcript="tilla write docs",
        response="ran write docs",
        spoken_audio=b"audio:ran write docs",
    )
    assert tts.spoken == [("ran write docs", True)]
    assert tilla_voice.tilla_voice_available(
        stt_service=FakeSTT("tilla write docs"),
        tts_service=tts,
    )


@pytest.mark.asyncio
async def test_chat_handler_voice_command_records_reply(monkeypatch):
    saved = {"count": 0}

    class Session:
        id = "session-1"

        def __init__(self):
            self.messages = []

        def add_message(self, message):
            self.messages.append((message.role, message.content))

    class SessionManager:
        def save_sessions(self):
            saved["count"] += 1

    monkeypatch.setattr(
        "src.chat_handler.run_tilla_voice_command",
        lambda audio_bytes: tilla_voice.TillaVoiceResult(
            transcript="tilla write a file",
            response="ran write a file",
            spoken_audio=b"audio",
        ),
    )
    monkeypatch.setattr("src.chat_handler.tilla_voice_available", lambda: True)
    database = types.ModuleType("src.database")
    database.update_session_last_accessed = lambda session_id: saved.update(last=session_id)
    monkeypatch.setitem(sys.modules, "src.database", database)

    handler = ChatHandler(
        session_manager=SessionManager(),
        memory_manager=None,
        chat_processor=None,
        research_handler=None,
        preset_manager=None,
        upload_handler=None,
    )
    session = Session()

    response = await handler.handle_tilla_voice_command(session, b"voice")

    assert response == {
        "response": "ran write a file",
        "transcript": "tilla write a file",
        "audio": "YXVkaW8=",
    }
    assert session.messages == [
        ("user", "tilla write a file"),
        ("assistant", "ran write a file"),
    ]
    assert saved == {"count": 1, "last": "session-1"}
