"""V4 STT config: env plumbing, language pinning, graceful fallback."""

from __future__ import annotations

import sys
import types

import pytest

from integrations.tilla_agent import stt_config


class FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeWhisperModel:
    instances: list["FakeWhisperModel"] = []

    def __init__(self, model_name: str, device: str = "cpu", compute_type: str = "int8") -> None:
        if device == "cuda":
            raise RuntimeError("no cuda in tests")
        self.model_name = model_name
        self.device = device
        self.kwargs: dict = {}
        FakeWhisperModel.instances.append(self)

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        info = types.SimpleNamespace(language=kwargs.get("language"))
        return [FakeSegment("tilla "), FakeSegment("check the tests")], info


@pytest.fixture
def fake_faster_whisper(monkeypatch: pytest.MonkeyPatch):
    FakeWhisperModel.instances.clear()
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return module


def test_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TILLA_STT_MODEL", raising=False)
    monkeypatch.delenv("TILLA_STT_LANGUAGE", raising=False)
    assert stt_config.configured_model() == "small"
    assert stt_config.configured_language() == "en"
    monkeypatch.setenv("TILLA_STT_MODEL", "distil-large-v3")
    monkeypatch.setenv("TILLA_STT_LANGUAGE", "en")
    assert stt_config.configured_model() == "distil-large-v3"


def test_transcribe_pins_language(fake_faster_whisper, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TILLA_STT_MODEL", raising=False)
    monkeypatch.delenv("TILLA_STT_LANGUAGE", raising=False)
    stt = stt_config.TillaVoiceSTT()
    assert stt.available
    text = stt.transcribe(b"audio")
    assert text == "tilla check the tests"
    model = FakeWhisperModel.instances[-1]
    assert model.model_name == "small"
    assert model.device == "cpu"  # cuda constructor raised; cpu fallback used
    assert model.kwargs["language"] == "en"
    assert model.kwargs["vad_filter"] is True


def test_falls_back_to_service_without_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # import -> ImportError

    class FallbackStt:
        available = True

        def transcribe(self, audio_bytes: bytes) -> str:
            return "fallback text"

    stt = stt_config.TillaVoiceSTT(fallback=FallbackStt())
    assert stt.available
    assert stt.transcribe(b"audio") == "fallback text"


def test_unavailable_without_whisper_or_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    stt = stt_config.TillaVoiceSTT(fallback=None)
    assert not stt.available
    assert stt.transcribe(b"audio") is None
