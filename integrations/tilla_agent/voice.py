"""Voice glue for routing spoken Tilla tasks through the chat command path."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from integrations.tilla_agent import segment_filter, speaker_gate
from integrations.tilla_agent.client import run_tilla_command

logger = logging.getLogger(__name__)

NOT_RECOGNIZED_RESPONSE = (
    "Voice not recognized — Tilla only responds to its enrolled owner. "
    "Re-enroll with: python -m tilla voice enroll"
)


class SpeechToText(Protocol):
    available: bool

    def transcribe(self, audio_bytes: bytes) -> str | None: ...


class TextToSpeech(Protocol):
    available: bool

    def synthesize(self, text: str, use_cache: bool = True) -> bytes | None: ...


@dataclass(frozen=True)
class TillaVoiceResult:
    transcript: str
    response: str
    spoken_audio: bytes | None


def parse_spoken_tilla_command(transcript: str) -> str | None:
    """Return task text for spoken `tilla ...` commands."""
    text = re.sub(r"\s+", " ", (transcript or "").strip())
    text = re.sub(r"^/tilla\b", "tilla", text, flags=re.IGNORECASE)
    match = re.match(r"^tilla[\s,:-]+(.+)$", text, flags=re.IGNORECASE)
    if not match:
        return None
    return match.group(1).strip()


def tilla_voice_available(
    *,
    stt_service: SpeechToText | None = None,
    tts_service: TextToSpeech | None = None,
) -> bool:
    """Detect whether server-side voice handling can be shown safely."""
    try:
        stt = stt_service or _default_stt_service()
        tts = tts_service or _default_tts_service()
        return bool(getattr(stt, "available", False) and getattr(tts, "available", False))
    except Exception as exc:
        logger.debug("Tilla voice unavailable: %s", exc)
        return False


def run_tilla_voice_command(
    audio_bytes: bytes,
    *,
    stt_service: SpeechToText | None = None,
    tts_service: TextToSpeech | None = None,
    command_runner: Callable[[str], str] = run_tilla_command,
    speaker_verifier: Callable[[bytes], speaker_gate.GateDecision] = speaker_gate.verify_speaker,
    segment_filter_fn: Callable[[bytes], segment_filter.FilterResult] | None = None,
) -> TillaVoiceResult | None:
    """Transcribe audio, route spoken Tilla commands, and synthesize the reply.

    Returns None when voice dependencies are absent, transcription fails, or the
    transcript is not a Tilla command. Callers can hide the feature in those
    cases without surfacing an error to the user.
    """
    if not audio_bytes:
        return None
    if segment_filter_fn is None:
        segment_filter_fn = _default_segment_filter

    try:
        stt = stt_service or _default_stt_service()
    except Exception as exc:
        logger.debug("Tilla STT unavailable: %s", exc)
        return None
    if not getattr(stt, "available", False):
        return None

    # V3: in bunched/noisy rooms, keep only the enrolled owner's voiced
    # segments before STT. Falls back to the raw audio when filtering can't
    # run (no profile / no embedder / decode fail). The filter only narrows
    # the audio — identity is always decided by the whole-utterance gate
    # below, never by a short-segment match (fail closed).
    stt_audio = audio_bytes
    filtered = segment_filter_fn(audio_bytes)
    if filtered.kept_wav is not None:
        stt_audio = filtered.kept_wav
        if filtered.dropped_count:
            logger.info(
                "Tilla segment filter kept %d/%d voiced segments",
                filtered.kept_count,
                filtered.kept_count + filtered.dropped_count,
            )
    elif filtered.segments and filtered.kept_count == 0:
        # Voiced speech was found and none of it matched the owner.
        response = NOT_RECOGNIZED_RESPONSE
        return TillaVoiceResult(
            transcript="",
            response=response,
            spoken_audio=_synthesize_response(response, tts_service=tts_service),
        )

    transcript = (stt.transcribe(stt_audio) or "").strip()
    task = parse_spoken_tilla_command(transcript)
    if task is None:
        return None

    # Whole-utterance identity gate. Per-segment matches over 0.4s chunks are
    # too noisy to certify the speaker, so verification runs unconditionally
    # on the audio being acted on (the owner-filtered wav when available).
    decision = speaker_verifier(stt_audio)
    if decision.verdict == "rejected":
        response = NOT_RECOGNIZED_RESPONSE
        return TillaVoiceResult(
            transcript=transcript,
            response=response,
            spoken_audio=_synthesize_response(response, tts_service=tts_service),
        )

    response = command_runner(task)
    spoken_audio = _synthesize_response(response, tts_service=tts_service)
    return TillaVoiceResult(
        transcript=transcript,
        response=response,
        spoken_audio=spoken_audio,
    )


def _synthesize_response(
    response: str,
    *,
    tts_service: TextToSpeech | None = None,
) -> bytes | None:
    try:
        tts = tts_service or _default_tts_service()
    except Exception as exc:
        logger.debug("Tilla TTS unavailable: %s", exc)
        return None
    if not getattr(tts, "available", False):
        return None
    try:
        return tts.synthesize(response)
    except Exception as exc:
        logger.debug("Tilla TTS synthesis failed: %s", exc)
        return None


def _default_segment_filter(audio_bytes: bytes) -> segment_filter.FilterResult:
    return segment_filter.filter_to_owner(
        audio_bytes,
        embed_segment_fn=speaker_gate.default_segment_embedder(),
    )


def _default_stt_service() -> SpeechToText:
    from integrations.tilla_agent.stt_config import build_tilla_stt

    return build_tilla_stt()


def _default_tts_service() -> TextToSpeech:
    from services.tts.tts_service import get_tts_service

    return get_tts_service()
