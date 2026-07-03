"""Speaker-identity gate for spoken Tilla commands.

Compares the utterance's speaker embedding against the profile enrolled with
``python -m tilla voice enroll`` (``~/.tilla/voice/profile.json``). The gate
auto-enables when a profile exists and can be switched off with
``TILLA_VOICE_STRICT=0``.

Fail-closed by design: once the owner has enrolled, an utterance that cannot
be verified (broken backend, undecodable audio) is rejected, not waved
through. This is a usability filter, not security-grade authentication.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.50
_FFMPEG_TIMEOUT_S = 30


@dataclass(frozen=True)
class GateDecision:
    verdict: str  # "accepted" | "rejected" | "disabled"
    similarity: Optional[float] = None
    reason: str = ""


def _profile_path() -> Path:
    home = Path(os.environ.get("TILLA_HOME", "~/.tilla")).expanduser()
    return home / "voice" / "profile.json"


def load_profile() -> Optional[dict]:
    path = _profile_path()
    if not path.is_file():
        return None
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Unreadable Tilla voice profile at %s: %s", path, exc)
        return None
    if not isinstance(profile, dict) or "mean_embedding" not in profile:
        logger.warning("Malformed Tilla voice profile at %s", path)
        return None
    return profile


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("embedding dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _decode_to_pcm(audio_bytes: bytes) -> tuple[list[float], int]:
    """Decode browser audio (webm/ogg/wav/...) to 16k mono float samples."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found; cannot decode audio for speaker gate")
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=audio_bytes,
        capture_output=True,
        timeout=_FFMPEG_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"audio decode failed: {proc.stderr.decode(errors='replace')[:200]}")
    raw = proc.stdout
    samples = [
        int.from_bytes(raw[i : i + 2], "little", signed=True) / 32768.0
        for i in range(0, len(raw) - 1, 2)
    ]
    return samples, 16000


def _resolve_onnx_model() -> str:
    model = os.environ.get("TILLA_VOICE_MODEL")
    if model:
        return model
    models_dir = Path(os.environ.get("TILLA_HOME", "~/.tilla")).expanduser() / "voice" / "models"
    candidates = sorted(models_dir.glob("*.onnx")) if models_dir.is_dir() else []
    if not candidates:
        raise RuntimeError("no speaker-embedding ONNX model found for speaker gate")
    return str(candidates[0])


def _sherpa_embed_samples(samples: Sequence[float], rate: int) -> list[float]:
    """Embed mono float samples via sherpa-onnx."""
    import sherpa_onnx  # noqa: PLC0415 — optional heavy dep

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=_resolve_onnx_model())
    )
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=rate, waveform=list(samples))
    stream.input_finished()
    return list(extractor.compute(stream))


def _sherpa_embed(audio_bytes: bytes) -> list[float]:
    """Embed raw uploaded audio via sherpa-onnx (model from TILLA_VOICE_MODEL
    or ~/.tilla/voice/models/*.onnx)."""
    samples, rate = _decode_to_pcm(audio_bytes)
    return _sherpa_embed_samples(samples, rate)


def default_segment_embedder() -> Optional[Callable[[Sequence[float], int], list[float]]]:
    """Samples-level embedder for segment filtering, or None when unavailable."""
    try:
        import sherpa_onnx  # noqa: F401, PLC0415 — availability probe only

        _resolve_onnx_model()
    except Exception as exc:
        logger.debug("segment embedder unavailable: %s", exc)
        return None
    return _sherpa_embed_samples


def verify_speaker(
    audio_bytes: bytes,
    *,
    embed_fn: Callable[[bytes], Sequence[float]] = _sherpa_embed,
    profile_loader: Callable[[], Optional[dict]] = load_profile,
) -> GateDecision:
    """Decide whether this utterance is the enrolled owner speaking."""
    if os.environ.get("TILLA_VOICE_STRICT", "1").strip().lower() in {"0", "false", "off"}:
        return GateDecision(verdict="disabled", reason="TILLA_VOICE_STRICT=0")

    profile = profile_loader()
    if profile is None:
        return GateDecision(verdict="disabled", reason="no voice profile enrolled")

    try:
        embedding = [float(v) for v in embed_fn(audio_bytes)]
        threshold = float(profile.get("threshold", DEFAULT_THRESHOLD))
        similarity = _cosine(embedding, profile["mean_embedding"])
    except Exception as exc:  # fail closed once enrolled
        logger.warning("Tilla speaker gate could not verify utterance: %s", exc)
        return GateDecision(verdict="rejected", reason=f"verification error: {exc}")

    if similarity >= threshold:
        return GateDecision(verdict="accepted", similarity=similarity)
    logger.info(
        "Tilla speaker gate rejected utterance (similarity %.3f < threshold %.3f)",
        similarity,
        threshold,
    )
    return GateDecision(
        verdict="rejected",
        similarity=similarity,
        reason=f"similarity {similarity:.3f} below threshold {threshold:.3f}",
    )
