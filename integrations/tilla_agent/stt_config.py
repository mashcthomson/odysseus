"""Indian-English-tuned STT for the Tilla voice path (V4).

Odysseus's global STT defaults to whisper ``base``, which is weak on accented
English. The Tilla voice path uses its own faster-whisper instance with a
stronger multilingual model and ``language='en'`` pinned (Whisper's Indian
English is materially better when the language is not auto-detected), without
changing the user's global STT settings.

Config (env):
- ``TILLA_STT_MODEL``    faster-whisper model size/path (default: ``small``;
  use ``distil-large-v3``/``large-v3`` when the GPU is free)
- ``TILLA_STT_LANGUAGE`` pinned language code (default: ``en``)

Falls back to the default Odysseus STT service when faster-whisper is not
importable, so the voice path never breaks.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "small"
DEFAULT_LANGUAGE = "en"


def configured_model() -> str:
    return os.environ.get("TILLA_STT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def configured_language() -> str:
    return os.environ.get("TILLA_STT_LANGUAGE", DEFAULT_LANGUAGE).strip() or DEFAULT_LANGUAGE


class TillaVoiceSTT:
    """faster-whisper STT with tilla-path model/language pinning."""

    def __init__(
        self,
        *,
        model: str | None = None,
        language: str | None = None,
        fallback=None,
    ) -> None:
        self.model_name = model or configured_model()
        self.language = language or configured_language()
        self._fallback = fallback
        self._whisper = None
        self._whisper_failed = False

    @property
    def available(self) -> bool:
        if self._get_whisper() is not None:
            return True
        return bool(self._fallback is not None and getattr(self._fallback, "available", False))

    def _get_whisper(self):
        if self._whisper is not None or self._whisper_failed:
            return self._whisper
        try:
            from faster_whisper import WhisperModel  # noqa: PLC0415 — optional heavy dep

            try:
                self._whisper = WhisperModel(self.model_name, device="cuda", compute_type="float16")
            except Exception:
                self._whisper = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            logger.info(
                "Tilla voice STT loaded faster-whisper '%s' (language=%s)",
                self.model_name,
                self.language,
            )
        except Exception as exc:
            logger.warning("Tilla voice STT unavailable (%s); using default service", exc)
            self._whisper_failed = True
        return self._whisper

    def transcribe(self, audio_bytes: bytes) -> Optional[str]:
        whisper = self._get_whisper()
        if whisper is None:
            if self._fallback is not None:
                return self._fallback.transcribe(audio_bytes)
            return None
        try:
            segments, _info = whisper.transcribe(
                io.BytesIO(audio_bytes),
                language=self.language,
                vad_filter=True,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            logger.warning("Tilla voice STT transcription failed: %s", exc)
            if self._fallback is not None:
                return self._fallback.transcribe(audio_bytes)
            return None


def build_tilla_stt():
    """Default STT for the tilla voice path: pinned whisper, service fallback."""
    fallback = None
    try:
        from services.stt.stt_service import get_stt_service  # noqa: PLC0415

        fallback = get_stt_service()
    except Exception as exc:
        logger.debug("default STT service unavailable as fallback: %s", exc)
    return TillaVoiceSTT(fallback=fallback)
