from __future__ import annotations

import sys
import types

import pytest

from integrations.tilla_agent import segment_filter, speaker_gate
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


def _kept_segment_filter(audio_bytes: bytes) -> segment_filter.FilterResult:
    """One short 0.4s segment cleared the per-segment threshold."""
    return segment_filter.FilterResult(
        kept_wav=b"kept-wav",
        segments=[segment_filter.Segment(0.0, 0.4, 0.9, True)],
        kept_count=1,
        dropped_count=0,
    )


def test_segment_filter_keep_does_not_bypass_utterance_gate():
    """Fail closed: a noisy 0.4s segment match must not certify identity.

    The segment filter narrows the audio; the whole-utterance verifier still
    makes the identity decision. A rejected utterance never runs the command.
    """
    verified: list[bytes] = []
    ran: list[str] = []

    def rejecting_verifier(audio_bytes: bytes) -> speaker_gate.GateDecision:
        verified.append(audio_bytes)
        return speaker_gate.GateDecision(verdict="rejected", similarity=0.2)

    result = tilla_voice.run_tilla_voice_command(
        b"voice",
        stt_service=FakeSTT("tilla delete everything"),
        tts_service=FakeTTS(),
        command_runner=lambda task: ran.append(task) or f"ran {task}",
        speaker_verifier=rejecting_verifier,
        segment_filter_fn=_kept_segment_filter,
    )

    assert verified == [b"kept-wav"]  # gate consulted, on the narrowed audio
    assert ran == []
    assert result is not None
    assert result.response == tilla_voice.NOT_RECOGNIZED_RESPONSE


def test_segment_filter_keep_still_runs_command_for_verified_owner():
    verified: list[bytes] = []

    def accepting_verifier(audio_bytes: bytes) -> speaker_gate.GateDecision:
        verified.append(audio_bytes)
        return speaker_gate.GateDecision(verdict="accepted", similarity=0.9)

    result = tilla_voice.run_tilla_voice_command(
        b"voice",
        stt_service=FakeSTT("tilla write docs"),
        tts_service=FakeTTS(),
        command_runner=lambda task: f"ran {task}",
        speaker_verifier=accepting_verifier,
        segment_filter_fn=_kept_segment_filter,
    )

    assert verified == [b"kept-wav"]
    assert result is not None
    assert result.response == "ran write docs"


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
