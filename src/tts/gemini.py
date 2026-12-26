from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Callable

from src.models import GEMINI_TTS_VOICES, Segment


def _synthesize_gemini_tts_all(
    segments: list[Segment],
    api_key: str,
    work_dir: Path,
    log: Callable[[str], None] | None,
    progress_cb: Callable[[float], None] | None,
) -> None:
    from google.genai import types
    from src.translators.gemini import make_genai_client

    def emit(msg: str) -> None:
        if log:
            log(msg)

    client = make_genai_client(api_key)
    tts_model = "gemini-2.5-flash-preview-tts"
    total = len(segments)

    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text.strip()
        if not text:
            seg.audio_path = None
            continue

        voice_name = GEMINI_TTS_VOICES.get(
            seg.role,
            GEMINI_TTS_VOICES.get(seg.gender, GEMINI_TTS_VOICES["male"]),
        )
        out_wav = work_dir / f"seg_{seg.id:05d}.wav"

        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                response = client.models.generate_content(
                    model=tts_model,
                    contents=f"Прочитай цю репліку природно українською мовою без зайвих коментарів:\n{text}",
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    ),
                )
                audio_bytes = None
                mime_type = "audio/L16;rate=24000"
                for cand in response.candidates or []:
                    for part in getattr(cand.content, "parts", []) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and inline.data:
                            audio_bytes = inline.data
                            mime_type = getattr(inline, "mime_type", mime_type) or mime_type
                            break
                    if audio_bytes:
                        break

                if not audio_bytes:
                    raise RuntimeError("Gemini TTS не повернув аудіодані.")

                if "wav" in mime_type.lower():
                    out_wav.write_bytes(audio_bytes)
                else:
                    with wave.open(str(out_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(24000)
                        wf.writeframes(audio_bytes)

                seg.audio_path = out_wav
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                emit(
                    f"Gemini TTS репліка #{seg.id}: тимчасова помилка ({attempt}/4), "
                    f"очікування {wait_sec} с..."
                )
                time.sleep(wait_sec)

        if last_err is not None:
            raise RuntimeError(f"Помилка Gemini TTS на репліці #{seg.id}: {last_err}")

        if progress_cb and total > 0:
            progress_cb(idx / total)
