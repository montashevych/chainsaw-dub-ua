from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape as xml_escape

from src.models import (
    AZURE_TTS_VOICES,
    ELEVENLABS_TTS_VOICES,
    GCLOUD_TTS_VOICES,
    OPENAI_TTS_VOICES,
    Segment,
)


def _normalize_tts_base_url(api_url: str) -> str:
    url = (api_url or "https://api.openai.com/v1").strip().rstrip("/")
    if url.endswith("/audio/speech"):
        return url[: -len("/audio/speech")]
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def _resolve_azure_tts_endpoint(url_or_region: str) -> str:
    raw = (url_or_region or "").strip().rstrip("/")
    if not raw or "api.openai.com" in raw.lower():
        raw = "westeurope"
    if not raw.startswith(("http://", "https://")):
        return f"https://{raw}.tts.speech.microsoft.com/cognitiveservices/v1"
    if raw.endswith("/cognitiveservices/v1"):
        return raw
    return raw + "/cognitiveservices/v1"


def _synthesize_azure_tts_all(
    segments: list[Segment],
    api_url: str,
    api_key: str,
    work_dir: Path,
    log: Callable[[str], None] | None,
    progress_cb: Callable[[float], None] | None,
) -> None:
    """Synthesize Ukrainian speech via Azure AI Speech REST API (500K chars/month free F0 tier)."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для Azure AI Speech TTS потрібно вказати API-ключ Azure (і регіон, напр. westeurope), "
            "або перемкнути озвучку на локальний HolosTTS."
        )

    endpoint = _resolve_azure_tts_endpoint(api_url)
    total = len(segments)
    emit(f"Озвучення {total} реплік через Azure AI Speech ({endpoint})...")

    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text.strip()
        if not text:
            seg.audio_path = None
            continue

        voice_name, pitch = AZURE_TTS_VOICES.get(
            seg.role,
            AZURE_TTS_VOICES.get(seg.gender, AZURE_TTS_VOICES["male"]),
        )
        ssml = (
            "<speak version='1.0' xml:lang='uk-UA'>"
            f"<voice name='{voice_name}'>"
            f"<prosody pitch='{pitch}'>{xml_escape(text)}</prosody>"
            "</voice></speak>"
        )
        out_wav = work_dir / f"seg_{seg.id:05d}.wav"

        last_err: Exception | None = None
        for attempt in range(1, 5):
            req = urllib.request.Request(
                endpoint,
                data=ssml.encode("utf-8"),
                headers={
                    "Ocp-Apim-Subscription-Key": key,
                    "Content-Type": "application/ssml+xml",
                    "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
                    "User-Agent": "VideoDubUA",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    out_wav.write_bytes(resp.read())
                seg.audio_path = out_wav
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Azure TTS репліка #{seg.id}: HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка Azure TTS (HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Azure TTS репліка #{seg.id}: помилка ({attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                break

        if last_err is not None:
            raise RuntimeError(f"Помилка Azure TTS на репліці #{seg.id}: {last_err}")

        if progress_cb and total > 0:
            progress_cb(idx / total)


def _synthesize_gcloud_tts_all(
    segments: list[Segment],
    api_key: str,
    model: str,
    work_dir: Path,
    log: Callable[[str], None] | None,
    progress_cb: Callable[[float], None] | None,
) -> None:
    """Synthesize Ukrainian speech via Google Cloud Text-to-Speech API (1M chars/month free WaveNet)."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для Google Cloud TTS потрібно вказати API-ключ Google Cloud, "
            "або перемкнути озвучку на локальний HolosTTS."
        )

    endpoint = f"https://texttospeech.googleapis.com/v1/text:synthesize?key={urllib.parse.quote(key)}"
    custom_voice = (model or "").strip()
    total = len(segments)
    emit(f"Озвучення {total} реплік через Google Cloud TTS (WaveNet/Neural2)...")

    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text.strip()
        if not text:
            seg.audio_path = None
            continue

        default_voice, pitch = GCLOUD_TTS_VOICES.get(
            seg.role,
            GCLOUD_TTS_VOICES.get(seg.gender, GCLOUD_TTS_VOICES["male"]),
        )
        voice_name = custom_voice if custom_voice.startswith("uk-UA-") else default_voice
        out_wav = work_dir / f"seg_{seg.id:05d}.wav"
        payload = {
            "input": {"text": text},
            "voice": {"languageCode": "uk-UA", "name": voice_name},
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": 24000,
                "pitch": pitch,
            },
        }

        last_err: Exception | None = None
        for attempt in range(1, 5):
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                audio_b64 = resp_json.get("audioContent")
                if not audio_b64:
                    raise RuntimeError("Google Cloud TTS повернув порожній audioContent.")
                out_wav.write_bytes(base64.b64decode(audio_b64))
                seg.audio_path = out_wav
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Google Cloud TTS репліка #{seg.id}: HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка Google Cloud TTS (HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Google Cloud TTS репліка #{seg.id}: помилка ({attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                break

        if last_err is not None:
            raise RuntimeError(f"Помилка Google Cloud TTS на репліці #{seg.id}: {last_err}")

        if progress_cb and total > 0:
            progress_cb(idx / total)


def _synthesize_openai_tts_all(
    segments: list[Segment],
    api_url: str,
    api_key: str,
    model: str,
    work_dir: Path,
    log: Callable[[str], None] | None,
    progress_cb: Callable[[float], None] | None,
) -> None:
    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для OpenAI TTS потрібно вказати TTS API-ключ, "
            "або перемкнути озвучку на локальний HolosTTS."
        )

    endpoint = _normalize_tts_base_url(api_url) + "/audio/speech"
    chosen_model = (model or "gpt-4o-mini-tts").strip()
    total = len(segments)
    emit(f"Озвучення {total} реплік через OpenAI TTS ({endpoint}, модель '{chosen_model}')...")

    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text.strip()
        if not text:
            seg.audio_path = None
            continue

        voice = OPENAI_TTS_VOICES.get(
            seg.role,
            OPENAI_TTS_VOICES.get(seg.gender, OPENAI_TTS_VOICES["male"]),
        )
        out_wav = work_dir / f"seg_{seg.id:05d}.wav"
        payload = {
            "model": chosen_model,
            "voice": voice,
            "input": text,
            "response_format": "wav",
        }

        last_err: Exception | None = None
        for attempt in range(1, 5):
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    out_wav.write_bytes(resp.read())
                seg.audio_path = out_wav
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"OpenAI TTS репліка #{seg.id}: HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка OpenAI TTS (HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"OpenAI TTS репліка #{seg.id}: помилка ({attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                break

        if last_err is not None:
            raise RuntimeError(f"Помилка OpenAI TTS на репліці #{seg.id}: {last_err}")

        if progress_cb and total > 0:
            progress_cb(idx / total)


def _synthesize_elevenlabs_tts_all(
    segments: list[Segment],
    api_key: str,
    model: str,
    work_dir: Path,
    log: Callable[[str], None] | None,
    progress_cb: Callable[[float], None] | None,
) -> None:
    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для ElevenLabs TTS потрібно вказати TTS API-ключ, "
            "або перемкнути озвучку на локальний HolosTTS."
        )

    chosen_model = (model or "eleven_multilingual_v2").strip()
    if chosen_model.startswith("gpt-") or chosen_model.startswith("tts-"):
        chosen_model = "eleven_multilingual_v2"
    total = len(segments)
    emit(f"Озвучення {total} реплік через ElevenLabs TTS (модель '{chosen_model}')...")

    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text.strip()
        if not text:
            seg.audio_path = None
            continue

        voice_id = ELEVENLABS_TTS_VOICES.get(
            seg.role,
            ELEVENLABS_TTS_VOICES.get(seg.gender, ELEVENLABS_TTS_VOICES["male"]),
        )
        endpoint = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        out_mp3 = work_dir / f"seg_{seg.id:05d}.mp3"
        payload = {
            "text": text,
            "model_id": chosen_model,
        }

        last_err: Exception | None = None
        for attempt in range(1, 5):
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "xi-api-key": key,
                    "Accept": "audio/mpeg",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    out_mp3.write_bytes(resp.read())
                seg.audio_path = out_mp3
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"ElevenLabs TTS репліка #{seg.id}: HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка ElevenLabs TTS (HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"ElevenLabs TTS репліка #{seg.id}: помилка ({attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                break

        if last_err is not None:
            raise RuntimeError(f"Помилка ElevenLabs TTS на репліці #{seg.id}: {last_err}")

        if progress_cb and total > 0:
            progress_cb(idx / total)
