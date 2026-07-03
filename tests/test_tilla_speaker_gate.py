"""V2 speaker gate: accept/reject/disabled paths and voice-glue wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrations.tilla_agent import speaker_gate, voice


def make_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, threshold: float = 0.6) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    voice_dir = tmp_path / "voice"
    voice_dir.mkdir(parents=True)
    (voice_dir / "profile.json").write_text(
        json.dumps(
            {
                "version": 1,
                "threshold": threshold,
                "mean_embedding": [1.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )


class FakeStt:
    available = True

    def __init__(self, transcript: str = "tilla list the repo files") -> None:
        self.transcript = transcript

    def transcribe(self, audio_bytes: bytes) -> str:
        return self.transcript


class FakeTts:
    available = True

    def synthesize(self, text: str, use_cache: bool = True) -> bytes:
        return b"AUDIO:" + text[:16].encode()


def test_gate_disabled_without_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    decision = speaker_gate.verify_speaker(b"xxx", embed_fn=lambda b: [1.0, 0.0, 0.0])
    assert decision.verdict == "disabled"
    assert "no voice profile" in decision.reason


def test_gate_disabled_by_strict_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)
    monkeypatch.setenv("TILLA_VOICE_STRICT", "0")
    decision = speaker_gate.verify_speaker(b"xxx", embed_fn=lambda b: [0.0, 1.0, 0.0])
    assert decision.verdict == "disabled"


def test_gate_accepts_matching_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)
    decision = speaker_gate.verify_speaker(b"xxx", embed_fn=lambda b: [0.99, 0.05, 0.0])
    assert decision.verdict == "accepted"
    assert decision.similarity == pytest.approx(1.0, abs=0.01)


def test_gate_rejects_other_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)
    decision = speaker_gate.verify_speaker(b"xxx", embed_fn=lambda b: [0.0, 1.0, 0.0])
    assert decision.verdict == "rejected"
    assert decision.similarity is not None and decision.similarity < 0.2


def test_gate_fails_closed_on_backend_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)

    def broken(_: bytes) -> list[float]:
        raise RuntimeError("no onnx model")

    decision = speaker_gate.verify_speaker(b"xxx", embed_fn=broken)
    assert decision.verdict == "rejected"
    assert "verification error" in decision.reason


def test_voice_glue_blocks_rejected_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)
    calls: list[str] = []

    result = voice.run_tilla_voice_command(
        b"audio",
        stt_service=FakeStt(),
        tts_service=FakeTts(),
        command_runner=lambda task: calls.append(task) or "ran",
        speaker_verifier=lambda b: speaker_gate.GateDecision(verdict="rejected", similarity=0.1),
    )

    assert calls == []  # the task must NOT execute
    assert result is not None
    assert "not recognized" in result.response.lower()
    assert result.spoken_audio is not None


def test_voice_glue_runs_for_accepted_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_profile(tmp_path, monkeypatch)
    result = voice.run_tilla_voice_command(
        b"audio",
        stt_service=FakeStt(),
        tts_service=FakeTts(),
        command_runner=lambda task: f"ran:{task}",
        speaker_verifier=lambda b: speaker_gate.GateDecision(verdict="accepted", similarity=0.9),
    )
    assert result is not None
    assert result.response.startswith("ran:")


def test_voice_glue_runs_when_gate_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))  # no profile -> disabled
    result = voice.run_tilla_voice_command(
        b"audio",
        stt_service=FakeStt(),
        tts_service=FakeTts(),
        command_runner=lambda task: f"ran:{task}",
    )
    assert result is not None
    assert result.response.startswith("ran:")
