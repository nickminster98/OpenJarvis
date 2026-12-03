"""Fish Audio text-to-speech backend.

Uses the Fish Audio REST API (https://docs.fish.audio) for voice synthesis.
Requires the FISH_AUDIO_API_KEY environment variable or an ``api_key``.

Optional environment variables:

* ``FISH_AUDIO_MODEL`` — TTS model sent in the ``model`` header (default ``s1``).
* ``FISH_AUDIO_VOICE_ID`` — default voice model ID (``reference_id``). When no
  voice is set, Fish Audio uses its own default voice.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any, List, TypeVar

import httpx

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_FISH_AUDIO_API_BASE = "https://api.fish.audio"
_DEFAULT_MODEL = "s1"

# Kokoro-style IDs ("bm_george", "pf_dora"). SpeechConfig.voice_id defaults to
# a Kokoro voice, so it can reach this backend; Fish Audio would reject it.
_KOKORO_VOICE_RE = re.compile(r"^[a-z][fm]_[a-z]+$")

_SAMPLE_RATE = 44100
_OUTPUT_FORMATS = ("mp3", "wav", "pcm", "opus")
_ResponseT = TypeVar("_ResponseT")


def _normalize_api_key(value: str) -> str:
    key = value.strip()
    if any(not 33 <= ord(char) <= 126 for char in key):
        # Reject unsupported header characters without echoing the credential.
        raise ValueError("Fish Audio API key contains unsupported characters")
    return key


def _request(
    request: Callable[..., httpx.Response],
    path: str,
    api_key: str,
    read_response: Callable[[httpx.Response], _ResponseT],
    *,
    headers: dict[str, str] | None = None,
    **kwargs: Any,
) -> _ResponseT:
    """Keep provider request/response details out of errors and their tracebacks."""
    key = _normalize_api_key(api_key)
    if not key:
        raise RuntimeError("FISH_AUDIO_API_KEY not set")
    try:
        response = request(
            f"{_FISH_AUDIO_API_BASE}{path}",
            headers={"Authorization": f"Bearer {key}", **(headers or {})},
            **kwargs,
        )
        response.raise_for_status()
        return read_response(response)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        hint = " (check FISH_AUDIO_API_KEY)" if status in (401, 403) else ""
        raise RuntimeError(f"Fish Audio request failed (HTTP {status}){hint}") from None
    except Exception as exc:
        # Preserve the error category, never its message, headers, URL, or body.
        raise RuntimeError(
            f"Fish Audio request failed ({type(exc).__name__})"
        ) from None


def _voice_ids(response: httpx.Response) -> List[str]:
    payload = response.json()
    items = payload.get("items", []) if isinstance(payload, dict) else None
    if not isinstance(items, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("_id"), str)
        for item in items
    ):
        raise ValueError("Invalid voice list")
    return [item["_id"] for item in items]


def _fish_audio_synthesize(
    api_key: str,
    text: str,
    voice_id: str = "",
    model: str = _DEFAULT_MODEL,
    output_format: str = "mp3",
    speed: float = 1.0,
) -> bytes:
    """Call the Fish Audio TTS API and return raw audio bytes."""
    body: dict[str, Any] = {
        "text": text,
        "format": output_format,
        "sample_rate": _SAMPLE_RATE,
        "normalize": True,
        "latency": "normal",
    }
    if output_format == "mp3":
        body["mp3_bitrate"] = 128
    if voice_id:
        body["reference_id"] = voice_id
    if speed != 1.0:
        # Fish Audio accepts prosody speed in [0.5, 2.0]
        body["prosody"] = {"speed": max(0.5, min(2.0, speed))}
    return _request(
        httpx.post,
        "/v1/tts",
        api_key,
        lambda response: response.content,
        headers={"model": model},
        json=body,
        timeout=120.0,
    )


@TTSRegistry.register("fish_audio")
class FishAudioTTSBackend(TTSBackend):
    """Fish Audio TTS backend — cloud synthesis with custom/cloned voices."""

    backend_id = "fish_audio"

    def __init__(
        self, *, api_key: str = "", model: str = "", voice_id: str = ""
    ) -> None:
        self._api_key = _normalize_api_key(
            api_key or os.environ.get("FISH_AUDIO_API_KEY", "")
        )
        self._model = model or os.environ.get("FISH_AUDIO_MODEL", _DEFAULT_MODEL)
        self._voice_id = voice_id or os.environ.get("FISH_AUDIO_VOICE_ID", "")

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "mp3",
    ) -> TTSResult:
        if not self._api_key:
            raise RuntimeError("FISH_AUDIO_API_KEY not set")

        if _KOKORO_VOICE_RE.match(voice_id):
            voice_id = ""
        voice_id = voice_id or self._voice_id
        fmt = output_format if output_format in _OUTPUT_FORMATS else "mp3"

        audio = _fish_audio_synthesize(
            self._api_key,
            text,
            voice_id=voice_id,
            model=self._model,
            output_format=fmt,
            speed=speed,
        )
        return TTSResult(
            audio=audio,
            format=fmt,
            voice_id=voice_id,
            sample_rate=_SAMPLE_RATE,
            metadata={"backend": "fish_audio", "model": self._model},
        )

    def available_voices(self) -> List[str]:
        """Return the IDs of the voice models owned by this API key's account."""
        if not self._api_key:
            return []
        return _request(
            httpx.get,
            "/model",
            self._api_key,
            _voice_ids,
            params={"self": "true", "page_size": 100},
            timeout=30.0,
        )

    def health(self) -> bool:
        return bool(self._api_key)
