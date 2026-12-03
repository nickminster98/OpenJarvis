"""Tests for the Fish Audio TTS backend (HTTP is mocked; no key or network)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.fish_audio_tts import FishAudioTTSBackend

_FAKE_KEY = "fake-fish-key"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("FISH_AUDIO_API_KEY", "FISH_AUDIO_MODEL", "FISH_AUDIO_VOICE_ID"):
        monkeypatch.delenv(var, raising=False)


def _response(status: int = 200, content: bytes = b"", json: object = None):
    request = httpx.Request("POST", "https://api.fish.audio/v1/tts")
    if json is not None:
        return httpx.Response(status, json=json, request=request)
    return httpx.Response(status, content=content, request=request)


def test_fish_audio_registered():
    TTSRegistry.register_value("fish_audio", FishAudioTTSBackend)
    assert TTSRegistry.contains("fish_audio")


def test_health_requires_key(monkeypatch):
    assert FishAudioTTSBackend().health() is False
    assert FishAudioTTSBackend(api_key=_FAKE_KEY).health() is True
    monkeypatch.setenv("FISH_AUDIO_API_KEY", _FAKE_KEY)
    assert FishAudioTTSBackend().health() is True


def test_synthesize_without_key_raises():
    with pytest.raises(RuntimeError, match="FISH_AUDIO_API_KEY not set"):
        FishAudioTTSBackend().synthesize("Hello")


def test_synthesize_sends_expected_request():
    post = MagicMock(return_value=_response(content=b"fake-mp3"))
    backend = FishAudioTTSBackend(api_key=_FAKE_KEY, voice_id="voice123")
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        result = backend.synthesize("Hello there", speed=1.5)

    assert result.audio == b"fake-mp3"
    assert result.format == "mp3"
    assert result.voice_id == "voice123"
    assert result.metadata == {"backend": "fish_audio", "model": "s1"}

    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://api.fish.audio/v1/tts"
    assert kwargs["headers"]["Authorization"] == f"Bearer {_FAKE_KEY}"
    assert kwargs["headers"]["model"] == "s1"
    body = kwargs["json"]
    assert body["text"] == "Hello there"
    assert body["format"] == "mp3"
    assert body["reference_id"] == "voice123"
    assert body["prosody"] == {"speed": 1.5}


def test_default_voice_omits_reference_id_and_prosody():
    post = MagicMock(return_value=_response(content=b"audio"))
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        FishAudioTTSBackend(api_key=_FAKE_KEY).synthesize("Hi")

    body = post.call_args.kwargs["json"]
    assert "reference_id" not in body
    assert "prosody" not in body


def test_env_model_and_voice(monkeypatch):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", _FAKE_KEY)
    monkeypatch.setenv("FISH_AUDIO_MODEL", "speech-1.6")
    monkeypatch.setenv("FISH_AUDIO_VOICE_ID", "envvoice")
    post = MagicMock(return_value=_response(content=b"audio"))
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        FishAudioTTSBackend().synthesize("Hi")

    assert post.call_args.kwargs["headers"]["model"] == "speech-1.6"
    assert post.call_args.kwargs["json"]["reference_id"] == "envvoice"


@pytest.mark.parametrize("kokoro_voice", ["bm_george", "af_heart"])
def test_ignores_kokoro_voice_ids(kokoro_voice):
    post = MagicMock(return_value=_response(content=b"audio"))
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        result = FishAudioTTSBackend(api_key=_FAKE_KEY).synthesize(
            "Hi", voice_id=kokoro_voice
        )

    assert "reference_id" not in post.call_args.kwargs["json"]
    assert result.voice_id == ""


def test_speed_is_clamped():
    post = MagicMock(return_value=_response(content=b"audio"))
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        FishAudioTTSBackend(api_key=_FAKE_KEY).synthesize("Hi", speed=5.0)

    assert post.call_args.kwargs["json"]["prosody"] == {"speed": 2.0}


def test_unknown_format_falls_back_to_mp3():
    post = MagicMock(return_value=_response(content=b"audio"))
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        result = FishAudioTTSBackend(api_key=_FAKE_KEY).synthesize(
            "Hi", output_format="flac"
        )

    assert result.format == "mp3"
    assert post.call_args.kwargs["json"]["format"] == "mp3"


def test_http_error_does_not_leak_key():
    post = MagicMock(
        return_value=_response(401, json={"status": 401, "message": "Invalid Token"})
    )
    with patch("openjarvis.speech.fish_audio_tts.httpx.post", post):
        with pytest.raises(RuntimeError) as excinfo:
            FishAudioTTSBackend(api_key=_FAKE_KEY).synthesize("Hi")

    message = str(excinfo.value)
    assert "HTTP 401" in message
    assert "FISH_AUDIO_API_KEY" in message
    assert _FAKE_KEY not in message
    assert excinfo.value.__cause__ is None


def test_available_voices_parses_items():
    get = MagicMock(
        return_value=_response(json={"total": 2, "items": [{"_id": "a"}, {"_id": "b"}]})
    )
    with patch("openjarvis.speech.fish_audio_tts.httpx.get", get):
        voices = FishAudioTTSBackend(api_key=_FAKE_KEY).available_voices()

    assert voices == ["a", "b"]
    assert get.call_args.kwargs["params"]["self"] == "true"


def test_available_voices_without_key_is_empty():
    assert FishAudioTTSBackend().available_voices() == []


def test_discovery_includes_fish_audio(monkeypatch):
    from openjarvis.speech._tts_discovery import (
        TTS_BACKEND_ORDER,
        default_voice_for,
        get_tts_backend,
    )

    assert "fish_audio" in TTS_BACKEND_ORDER
    assert default_voice_for("fish_audio") == ""
    TTSRegistry.register_value("fish_audio", FishAudioTTSBackend)
    monkeypatch.setenv("FISH_AUDIO_API_KEY", _FAKE_KEY)
    backend = get_tts_backend("fish_audio")
    assert isinstance(backend, FishAudioTTSBackend)
