from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.asr.common import SR_16K, _merge_short_segments
from src.config import clear_cuda_cache as _clear_cuda
from src.models import Segment

_CUDA_DLLS_REGISTERED = False


def register_windows_cuda_dlls() -> None:
    """Register pip-installed NVIDIA CUDA/cuDNN and PyTorch DLL paths on Windows."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED or sys.platform != "win32":
        return

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    candidate_dirs = [
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "nvidia" / "cudnn" / "bin",
        site_packages / "nvidia" / "cuda_runtime" / "bin",
        site_packages / "torch" / "lib",
    ]

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for directory in candidate_dirs:
        if directory.is_dir():
            dir_str = str(directory)
            try:
                os.add_dll_directory(dir_str)
            except Exception:
                pass
            if dir_str not in path_entries:
                path_entries.insert(0, dir_str)

    os.environ["PATH"] = os.pathsep.join(path_entries)
    _CUDA_DLLS_REGISTERED = True


def _group_vad_regions(
    raw_regions: list[dict],
    total_samples: int,
    max_gap_sec: float = 0.55,
    max_chunk_sec: float = 18.0,
    pad_sec: float = 0.20,
) -> list[tuple[int, int]]:
    """Group nearby Silero VAD speech regions while strictly keeping separate scenes isolated."""
    if not raw_regions:
        return []

    max_gap = int(max_gap_sec * SR_16K)
    max_chunk = int(max_chunk_sec * SR_16K)
    pad = int(pad_sec * SR_16K)

    grouped: list[list[int]] = [[int(raw_regions[0]["start"]), int(raw_regions[0]["end"])]]
    for r in raw_regions[1:]:
        s, e = int(r["start"]), int(r["end"])
        prev_s, prev_e = grouped[-1]
        if (s - prev_e) <= max_gap and (e - prev_s) <= max_chunk:
            grouped[-1][1] = max(prev_e, e)
        else:
            grouped.append([s, e])

    # Apply gentle padding without overlapping neighboring groups
    padded: list[tuple[int, int]] = []
    for idx, (s, e) in enumerate(grouped):
        left_limit = padded[-1][1] if padded else 0
        right_limit = grouped[idx + 1][0] if idx + 1 < len(grouped) else total_samples
        ps = max(left_limit, s - pad)
        pe = min(right_limit, e + pad)
        if pe - ps >= int(0.35 * SR_16K):
            padded.append((ps, pe))
    return padded


def _normalize_chunk(chunk: np.ndarray) -> np.ndarray:
    """Boost quiet cinema dialogue cleanly so Whisper hears soft voices clearly."""
    peak = float(np.max(np.abs(chunk)))
    if peak < 1e-4:
        return chunk
    if peak < 0.35:
        gain = min(8.0, 0.70 / peak)
        return np.clip(chunk * gain, -0.98, 0.98).astype(np.float32)
    return chunk


def _detect_language_from_speech(model, audio_data: np.ndarray, chunks: list[tuple[int, int]]) -> tuple[str, float]:
    """Detect language from actual speech chunks instead of a silent movie intro."""
    if not chunks:
        return "en", 0.0

    # Pick up to 4 longest speech chunks (total <= 28 seconds) for accurate language ID
    ranked = sorted(chunks, key=lambda c: c[1] - c[0], reverse=True)
    sample_parts = []
    collected = 0
    max_samples = 28 * SR_16K
    for s, e in ranked[:6]:
        part = _normalize_chunk(audio_data[s:e])
        sample_parts.append(part)
        collected += len(part)
        if collected >= max_samples:
            break

    probe_audio = np.ascontiguousarray(np.concatenate(sample_parts)[:max_samples], dtype=np.float32)
    lang, prob, _ = model.detect_language(probe_audio)
    return str(lang or "en"), float(prob or 0.0)


def _get_free_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes / (1024**3)
    except Exception:
        pass
    return 0.0


def _pick_whisper_candidates(model_name: str, free_vram_gb: float) -> list[tuple[str, str]]:
    """Choose safe Whisper (device, compute_type) attempts based on actual free VRAM to avoid C++ OOM abort."""
    is_large_full = model_name in ("large-v3", "large-v2", "large")
    min_fp16 = 4.2 if is_large_full else 2.5
    min_int8 = 2.2 if is_large_full else 1.4

    candidates: list[tuple[str, str]] = []
    if free_vram_gb >= min_fp16:
        candidates.append(("cuda", "float16"))
    if free_vram_gb >= min_int8:
        candidates.append(("cuda", "int8_float16"))
        candidates.append(("cuda", "int8"))
    candidates.append(("cpu", "int8"))
    return candidates


def transcribe_audio_local(
    audio_wav: Path,
    model_name: str = "large-v3-turbo",
    source_language: str | None = None,
    asr_backend: str = "local_whisper",
    asr_api_url: str = "https://api.groq.com/openai/v1",
    asr_api_key: str = "",
    asr_api_model: str = "whisper-large-v3-turbo",
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[Segment], str]:
    """Transcribe movie/video audio using local GPU Whisper (default) or OpenAI-compatible Whisper API."""
    register_windows_cuda_dlls()

    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    def emit(msg: str) -> None:
        if log:
            log(msg)

    audio_data, sr = sf.read(str(audio_wav), dtype="float32", always_2d=False)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    if sr != SR_16K:
        audio_data = resample_poly(audio_data, SR_16K, sr).astype(np.float32)
    audio_data = np.ascontiguousarray(audio_data, dtype=np.float32)
    total_samples = len(audio_data)
    total_duration = total_samples / SR_16K

    emit("Пошук мовленнєвих фрагментів (Silero VAD)...")
    vad_regions = get_speech_timestamps(
        audio_data,
        VadOptions(
            threshold=0.38,
            min_speech_duration_ms=300,
            min_silence_duration_ms=400,
            speech_pad_ms=150,
        ),
    )
    chunks = _group_vad_regions(vad_regions, total_samples)
    if not chunks:
        # Fallback to full audio if VAD found nothing
        chunks = [(0, total_samples)]
    emit(f"Знайдено {len(chunks)} мовленнєвих блоків у {total_duration:.1f} с аудіо.")

    free_vram_gb = _get_free_vram_gb()
    if free_vram_gb > 0:
        emit(f"Вільна VRAM перед Whisper: {free_vram_gb:.1f} ГБ.")

    candidates = _pick_whisper_candidates(model_name, free_vram_gb)
    model = None
    used_device = "cuda"
    for device, compute_type in candidates:
        try:
            emit(
                f"Завантаження Whisper '{model_name}' на {device.upper()} ({compute_type})..."
            )
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            used_device = device
            break
        except Exception as exc:
            emit(f"Не вдалося запустити Whisper на {device}/{compute_type}: {exc}")

    if model is None:
        raise RuntimeError("Не вдалося ініціалізувати модель Whisper на жодному пристрої.")

    try:
        if source_language:
            detected_lang = source_language
            emit(f"Мова оригіналу (задана вручну): {detected_lang}")
        else:
            detected_lang, prob = _detect_language_from_speech(model, audio_data, chunks)
            emit(f"Автовизначена мова (за реальними діалогами): {detected_lang} ({prob:.0%})")

        emit(f"Розпізнавання {len(chunks)} мовленнєвих блоків ({used_device.upper()})...")
        segments: list[Segment] = []
        total_chunks = len(chunks)

        for idx, (s_samp, e_samp) in enumerate(chunks, start=1):
            offset_sec = s_samp / SR_16K
            chunk_end_sec = e_samp / SR_16K
            chunk_audio = _normalize_chunk(audio_data[s_samp:e_samp])

            raw_segs, _ = model.transcribe(
                chunk_audio,
                language=detected_lang,
                task="transcribe",
                beam_size=5,
                vad_filter=False,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.72,
                compression_ratio_threshold=2.4,
            )

            for item in raw_segs:
                text = (item.text or "").strip()
                if not text:
                    continue
                if getattr(item, "no_speech_prob", 0.0) > 0.78 and len(text) < 12:
                    continue

                words = list(getattr(item, "words", None) or [])
                local_start = float(words[0].start) if words else float(item.start)
                local_end = float(words[-1].end) if words else float(item.end)

                abs_start = max(offset_sec, min(chunk_end_sec, offset_sec + local_start))
                abs_end = max(abs_start + 0.15, min(chunk_end_sec, offset_sec + local_end))

                segments.append(
                    Segment(
                        id=len(segments) + 1,
                        start=abs_start,
                        end=abs_end,
                        text=text,
                    )
                )

            if progress_cb and total_chunks > 0:
                progress_cb(idx / total_chunks)

        merged = _merge_short_segments(segments)
        emit(f"Розпізнано {len(segments)} фраз → згруповано у {len(merged)} точних реплік.")
        return merged, detected_lang
    finally:
        del model
        _clear_cuda()
