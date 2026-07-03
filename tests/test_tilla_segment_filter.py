"""V3 owner-segment filtering: VAD, per-segment matching, glue wiring."""

from __future__ import annotations

import io
import json
import math
import wave
from pathlib import Path
from typing import Sequence

import pytest

from integrations.tilla_agent import segment_filter, speaker_gate, voice

RATE = 16000

OWNER_PROFILE = {
    "version": 1,
    "threshold": 0.6,
    "mean_embedding": [1.0, 0.0, 0.0],
}


def tone(seconds: float, *, freq: int = 440, amp: float = 0.5) -> list[float]:
    return [
        amp * math.sin(2 * math.pi * freq * i / RATE) for i in range(int(seconds * RATE))
    ]


def silence(seconds: float) -> list[float]:
    return [0.0] * int(seconds * RATE)


def fake_decode(audio_bytes: bytes) -> tuple[list[float], int]:
    """Tests pass raw wav bytes; decode with the wave module (no ffmpeg)."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        rate = wav.getframerate()
    samples = [
        int.from_bytes(frames[i : i + 2], "little", signed=True) / 32768.0
        for i in range(0, len(frames) - 1, 2)
    ]
    return samples, rate


def encode(samples: Sequence[float]) -> bytes:
    return segment_filter._encode_wav(samples, RATE)


def freq_keyed_embedder(chunk: Sequence[float], rate: int) -> list[float]:
    """Fake per-segment embedder: 440Hz-dominant chunks look like the owner."""
    # zero-crossing rate distinguishes the two synthetic "speakers"
    crossings = sum(
        1 for a, b in zip(chunk, chunk[1:]) if (a < 0) != (b < 0)
    )
    approx_freq = crossings * rate / (2 * len(chunk))
    if abs(approx_freq - 440) < 100:
        return [1.0, 0.0, 0.0]  # owner
    return [0.0, 1.0, 0.0]      # distractor


def test_energy_vad_finds_voiced_ranges() -> None:
    samples = silence(1.0) + tone(1.0) + silence(1.0) + tone(0.8) + silence(0.5)
    ranges = segment_filter.energy_vad(samples, RATE)
    assert len(ranges) == 2
    first_start, first_end = ranges[0]
    assert first_start / RATE == pytest.approx(1.0, abs=0.2)
    assert first_end / RATE == pytest.approx(2.0, abs=0.4)


def test_energy_vad_drops_blips() -> None:
    samples = silence(0.5) + tone(0.1) + silence(0.5)
    assert segment_filter.energy_vad(samples, RATE) == []


def test_filter_keeps_owner_drops_distractor() -> None:
    # owner (440Hz), gap, distractor (1800Hz), gap, owner again
    samples = (
        tone(1.0, freq=440) + silence(0.8) + tone(1.0, freq=1800) + silence(0.8) + tone(1.0, freq=440)
    )
    result = segment_filter.filter_to_owner(
        encode(samples),
        profile_loader=lambda: OWNER_PROFILE,
        decode_fn=fake_decode,
        embed_segment_fn=freq_keyed_embedder,
    )
    assert result.kept_wav is not None
    assert result.kept_count == 2
    assert result.dropped_count == 1
    kept_samples, rate = fake_decode(result.kept_wav)
    assert rate == RATE
    assert len(kept_samples) / RATE == pytest.approx(2.0, abs=0.5)


def test_filter_rejects_when_only_distractors_speak() -> None:
    samples = tone(1.5, freq=1800)
    result = segment_filter.filter_to_owner(
        encode(samples),
        profile_loader=lambda: OWNER_PROFILE,
        decode_fn=fake_decode,
        embed_segment_fn=freq_keyed_embedder,
    )
    assert result.kept_wav is None
    assert result.kept_count == 0 and result.dropped_count == 1
    assert "no segments matched" in result.reason


def test_filter_falls_back_without_embedder() -> None:
    result = segment_filter.filter_to_owner(
        b"anything",
        profile_loader=lambda: OWNER_PROFILE,
        embed_segment_fn=None,
    )
    assert result.kept_wav is None
    assert result.segments == []
    assert "no segment embedder" in result.reason


class FakeStt:
    available = True

    def __init__(self) -> None:
        self.seen: list[bytes] = []

    def transcribe(self, audio_bytes: bytes) -> str:
        self.seen.append(audio_bytes)
        return "tilla run the tests"


class FakeTts:
    available = True

    def synthesize(self, text: str, use_cache: bool = True) -> bytes:
        return b"AUDIO"


def test_glue_transcribes_filtered_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    stt = FakeStt()
    kept = segment_filter.FilterResult(kept_wav=b"KEPT", kept_count=1, dropped_count=2)

    result = voice.run_tilla_voice_command(
        b"raw-audio",
        stt_service=stt,
        tts_service=FakeTts(),
        command_runner=lambda task: f"ran:{task}",
        segment_filter_fn=lambda b: kept,
    )
    assert result is not None and result.response == "ran:run the tests"
    assert stt.seen == [b"KEPT"]  # STT saw only the owner's segments


def test_glue_rejects_before_stt_when_no_owner_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    stt = FakeStt()
    only_others = segment_filter.FilterResult(
        kept_wav=None,
        segments=[segment_filter.Segment(0.0, 1.0, 0.1, False)],
        kept_count=0,
        dropped_count=1,
        reason="no segments matched the enrolled speaker",
    )
    calls: list[str] = []
    result = voice.run_tilla_voice_command(
        b"raw-audio",
        stt_service=stt,
        tts_service=FakeTts(),
        command_runner=lambda task: calls.append(task) or "ran",
        segment_filter_fn=lambda b: only_others,
    )
    assert calls == []
    assert stt.seen == []  # rejected before any transcription
    assert result is not None
    assert "not recognized" in result.response.lower()


def test_glue_falls_back_to_gate_when_filter_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    unavailable = segment_filter.FilterResult(kept_wav=None, reason="no segment embedder available")
    result = voice.run_tilla_voice_command(
        b"raw-audio",
        stt_service=FakeStt(),
        tts_service=FakeTts(),
        command_runner=lambda task: f"ran:{task}",
        segment_filter_fn=lambda b: unavailable,
        speaker_verifier=lambda b: speaker_gate.GateDecision(verdict="rejected", similarity=0.2),
    )
    assert result is not None
    assert "not recognized" in result.response.lower()


def test_profile_roundtrip_matches_gate_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILLA_HOME", str(tmp_path))
    voice_dir = tmp_path / "voice"
    voice_dir.mkdir()
    (voice_dir / "profile.json").write_text(json.dumps(OWNER_PROFILE), encoding="utf-8")
    assert speaker_gate.load_profile() == OWNER_PROFILE
