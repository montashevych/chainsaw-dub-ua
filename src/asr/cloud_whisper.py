from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.asr.common import SR_16K, _merge_short_segments
from src.models import Segment


def _build_multipart_form(
    fields: list[tuple[str, str]],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "audio/wav",
) -> tuple[bytes, str]:
    boundary = f"----ChainsawDubUA{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _normalize_asr_base_url(api_url: str) -> str:
    url = (api_url or "https://api.groq.com/openai/v1").strip().rstrip("/")
    if url.endswith("/audio/transcriptions"):
        return url[: -len("/audio/transcriptions")]
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def transcribe_audio_cloud_api(
    audio_wav: Path,
    api_url: str = "https://api.groq.com/openai/v1",
    api_key: str = "",
    model_name: str = "whisper-large-v3-turbo",
    source_language: str | None = None,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[Segment], str]:
    """Transcribe audio via OpenAI-compatible Whisper API (Groq / OpenAI)."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для хмарного Whisper API потрібно вказати API-ключ (Groq або OpenAI), "
            "або перемкнути розпізнавання на локальний GPU (faster-whisper)."
        )

    base_url = _normalize_asr_base_url(api_url)
    endpoint = base_url + "/audio/transcriptions"
    chosen_model = (model_name or "whisper-large-v3-turbo").strip()

    audio_data, sr = sf.read(str(audio_wav), dtype="float32", always_2d=False)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    if sr != SR_16K:
        audio_data = resample_poly(audio_data, SR_16K, sr).astype(np.float32)
    audio_data = np.ascontiguousarray(audio_data, dtype=np.float32)

    chunk_samples = 600 * SR_16K  # 10 min @ 16kHz PCM16 mono (~19.2 MB < 25 MB limit)
    total_samples = len(audio_data)
    num_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)
    emit(
        f"Хмарне розпізнавання через Whisper API ({base_url}, модель '{chosen_model}', частин: {num_chunks})..."
    )

    segments: list[Segment] = []
    detected_lang = source_language or "en"

    for chunk_idx in range(num_chunks):
        s_samp = chunk_idx * chunk_samples
        e_samp = min(total_samples, s_samp + chunk_samples)
        offset_sec = s_samp / SR_16K
        chunk_audio = audio_data[s_samp:e_samp]

        wav_buf = io.BytesIO()
        sf.write(wav_buf, chunk_audio, SR_16K, format="WAV", subtype="PCM_16")
        wav_bytes = wav_buf.getvalue()

        fields: list[tuple[str, str]] = [
            ("model", chosen_model),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "segment"),
        ]
        if source_language:
            fields.append(("language", source_language))

        body, content_type = _build_multipart_form(
            fields=fields,
            file_field="file",
            filename=f"chunk_{chunk_idx:03d}.wav",
            file_bytes=wav_bytes,
            content_type="audio/wav",
        )

        resp_json = None
        last_err: Exception | None = None
        for attempt in range(1, 5):
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": content_type,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Whisper API: тимчасова помилка HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка Whisper API ({endpoint}, HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"Whisper API: мережева помилка (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                break

        if last_err is not None or resp_json is None:
            raise RuntimeError(f"Помилка Whisper API ({endpoint}): {last_err}")

        if chunk_idx == 0 and not source_language:
            api_lang = str(resp_json.get("language") or "").strip().lower()
            if api_lang:
                detected_lang = api_lang[:2] if len(api_lang) == 2 else api_lang

        for item in resp_json.get("segments") or []:
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            seg_start = offset_sec + float(item.get("start", 0.0))
            seg_end = offset_sec + float(item.get("end", seg_start + 0.5))
            if seg_end <= seg_start:
                seg_end = seg_start + 0.25
            segments.append(
                Segment(
                    id=len(segments) + 1,
                    start=seg_start,
                    end=seg_end,
                    text=text,
                )
            )

        if progress_cb:
            progress_cb((chunk_idx + 1) / num_chunks)

    merged = _merge_short_segments(segments)
    emit(f"Хмарний Whisper API: розпізнано {len(segments)} фраз → згруповано у {len(merged)} реплік (мова: {detected_lang}).")
    return merged, detected_lang
