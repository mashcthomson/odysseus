"""Pre-STT owner-segment filtering for bunched/noisy rooms.

Pipeline: energy VAD splits the utterance into voiced segments; each segment
gets a speaker embedding; only segments matching the enrolled profile are
kept and re-encoded as a wav for STT. Alternating speakers (people talking
around the owner) are filtered out this way.

Truly *overlapped* speech needs target-speaker extraction (a
VoiceFilter/SepFormer-class model conditioned on the enrolled embedding).
That hook exists behind ``TILLA_VOICE_TSE=1`` but is not implemented until a
CPU-tolerable model is validated — see ``_target_speaker_extract``.
"""

from __future__ import annotations

import io
import logging
import math
import os
import wave
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from integrations.tilla_agent import speaker_gate

logger = logging.getLogger(__name__)

FRAME_MS = 30
HANG_FRAMES = 8          # keep this many trailing low-energy frames voiced
MIN_SEGMENT_S = 0.4      # drop blips shorter than this
ENERGY_FLOOR = 1e-4      # absolute RMS floor for "definitely silence"


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    similarity: Optional[float] = None
    kept: bool = False


@dataclass(frozen=True)
class FilterResult:
    kept_wav: Optional[bytes]
    segments: list[Segment] = field(default_factory=list)
    kept_count: int = 0
    dropped_count: int = 0
    reason: str = ""


def energy_vad(
    samples: Sequence[float],
    rate: int,
    *,
    frame_ms: int = FRAME_MS,
    hang_frames: int = HANG_FRAMES,
    min_segment_s: float = MIN_SEGMENT_S,
) -> list[tuple[int, int]]:
    """Voiced (start, end) sample ranges via adaptive-threshold frame energy."""
    frame = max(1, int(rate * frame_ms / 1000))
    if not samples:
        return []
    rms = []
    for i in range(0, len(samples), frame):
        chunk = samples[i : i + frame]
        rms.append(math.sqrt(sum(s * s for s in chunk) / len(chunk)))
    sorted_rms = sorted(rms)
    noise_floor = sorted_rms[len(sorted_rms) // 10]  # 10th percentile
    mean_rms = sum(rms) / len(rms)
    # Two-sided threshold: 3x the noise floor normally, but never above half
    # the mean energy — otherwise audio with no silent frames (continuous
    # speech) would set the floor at speech level and detect nothing.
    threshold = max(ENERGY_FLOOR, min(noise_floor * 3.0, mean_rms * 0.5))

    ranges: list[tuple[int, int]] = []
    voiced_since: Optional[int] = None
    hang = 0
    for idx, value in enumerate(rms):
        if value >= threshold:
            if voiced_since is None:
                voiced_since = idx
            hang = hang_frames
        elif voiced_since is not None:
            if hang > 0:
                hang -= 1
            else:
                ranges.append((voiced_since * frame, idx * frame))
                voiced_since = None
    if voiced_since is not None:
        ranges.append((voiced_since * frame, len(samples)))
    min_len = int(min_segment_s * rate)
    return [(s, e) for s, e in ranges if e - s >= min_len]


def _encode_wav(samples: Sequence[float], rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(
            b"".join(
                int(max(-1.0, min(1.0, s)) * 32767).to_bytes(2, "little", signed=True)
                for s in samples
            )
        )
    return buf.getvalue()


def _target_speaker_extract(samples: Sequence[float], rate: int, profile: dict) -> Sequence[float]:
    """TSE hook (TILLA_VOICE_TSE=1): profile-conditioned overlapped-speech
    extraction. Not implemented — no CPU-tolerable model validated yet."""
    raise NotImplementedError(
        "target-speaker extraction is a documented hook; no CPU-tolerable model wired yet"
    )


def filter_to_owner(
    audio_bytes: bytes,
    *,
    profile_loader: Callable[[], Optional[dict]] = speaker_gate.load_profile,
    decode_fn: Callable[[bytes], tuple[list[float], int]] = speaker_gate._decode_to_pcm,
    embed_segment_fn: Optional[Callable[[Sequence[float], int], Sequence[float]]] = None,
    vad_fn: Callable[..., list[tuple[int, int]]] = energy_vad,
) -> FilterResult:
    """Keep only the enrolled owner's voiced segments, re-encoded as wav.

    Returns kept_wav=None (with a reason) whenever filtering cannot run —
    callers fall back to the unfiltered audio + whole-utterance gate, so this
    never breaks the voice path.
    """
    profile = profile_loader()
    if profile is None:
        return FilterResult(kept_wav=None, reason="no voice profile enrolled")
    if embed_segment_fn is None:
        return FilterResult(kept_wav=None, reason="no segment embedder available")

    try:
        samples, rate = decode_fn(audio_bytes)
    except Exception as exc:
        logger.warning("segment filter could not decode audio: %s", exc)
        return FilterResult(kept_wav=None, reason=f"decode failed: {exc}")

    if os.environ.get("TILLA_VOICE_TSE", "0").strip() == "1":
        try:
            samples = list(_target_speaker_extract(samples, rate, profile))
        except NotImplementedError as exc:
            logger.info("TILLA_VOICE_TSE requested but unavailable: %s", exc)

    threshold = float(profile.get("threshold", speaker_gate.DEFAULT_THRESHOLD))
    mean = profile["mean_embedding"]

    segments: list[Segment] = []
    kept_samples: list[float] = []
    for start, end in vad_fn(samples, rate):
        chunk = samples[start:end]
        try:
            embedding = [float(v) for v in embed_segment_fn(chunk, rate)]
            similarity = speaker_gate._cosine(embedding, mean)
        except Exception as exc:
            logger.warning("segment embed failed (%.1fs-%.1fs): %s", start / rate, end / rate, exc)
            segments.append(Segment(start / rate, end / rate, None, False))
            continue
        kept = similarity >= threshold
        segments.append(Segment(start / rate, end / rate, similarity, kept))
        if kept:
            kept_samples.extend(chunk)

    kept_count = sum(1 for s in segments if s.kept)
    dropped = len(segments) - kept_count
    if kept_count == 0:
        return FilterResult(
            kept_wav=None,
            segments=segments,
            kept_count=0,
            dropped_count=dropped,
            reason="no segments matched the enrolled speaker",
        )
    return FilterResult(
        kept_wav=_encode_wav(kept_samples, rate),
        segments=segments,
        kept_count=kept_count,
        dropped_count=dropped,
    )
