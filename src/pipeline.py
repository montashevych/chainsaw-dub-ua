from __future__ import annotations

import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.asr import transcribe_audio
from src.audio.ffmpeg import (
    extract_audio_wav,
    has_audio_stream,
    list_audio_streams,
    mux_dubbed_video,
    pick_audio_stream_index,
    trim_video_copy,
)
from src.audio.mixer import build_mixed_audio
from src.audio.separator import separate_background_audio
from src.models import CHARACTER_ROLES, DubbingConfig, DubbingResult, Segment
from src.translators import (
    resolve_lmstudio_model,
    translate_segments,
    unload_lmstudio_models,
    unload_ollama_model,
    write_srt,
)
from src.tts import synthesize_segments


def _safe_stem(path: Path) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", path.stem, flags=re.UNICODE).strip("_")
    return cleaned[:60] or "video"


def _save_job_state(
    job_dir: Path,
    stem: str,
    source_video: Path,
    detected_lang: str,
    audio_idx: int,
    dubbing_mode: str,
    output_format: str,
    keep_original_track: bool,
    save_subtitles: bool,
    segments: list[Segment],
    output_video: Path | None = None,
) -> None:
    meta = {
        "stem": stem,
        "source_video": str(source_video),
        "detected_language": detected_lang,
        "audio_stream_index": audio_idx,
        "dubbing_mode": dubbing_mode,
        "output_format": output_format,
        "keep_original_track": keep_original_track,
        "save_subtitles": save_subtitles,
        "output_video": str(output_video) if output_video else "",
        "segments_count": len(segments),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (job_dir / "job_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    transcript_data = [
        {
            "id": s.id,
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "gender": s.gender,
            "role": s.role,
            "orig": s.text,
            "uk": s.translated_text,
        }
        for s in segments
    ]
    (job_dir / "transcript.json").write_text(
        json.dumps(transcript_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_job_state(job_dir: Path) -> tuple[dict, list[Segment]]:
    """Load saved metadata and transcript segments from a previous dubbing job."""
    meta_path = job_dir / "job_meta.json"
    transcript_path = job_dir / "transcript.json"
    if not meta_path.exists() or not transcript_path.exists():
        raise FileNotFoundError(f"У папці {job_dir.name} немає збереженого стану проєкту.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_segs = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = []
    for item in raw_segs:
        raw_role = str(item.get("role") or "")
        if raw_role not in CHARACTER_ROLES:
            raw_role = "female_1" if item.get("gender") == "female" else "male_1"
        gender = "female" if raw_role.startswith("female") else "male"
        segments.append(
            Segment(
                id=int(item["id"]),
                start=float(item["start"]),
                end=float(item["end"]),
                text=str(item.get("orig", "")),
                translated_text=str(item.get("uk", "")),
                gender=gender,
                role=raw_role,  # type: ignore[arg-type]
            )
        )
    return meta, segments


def _file_has_data(path: Path, min_bytes: int = 100_000) -> bool:
    try:
        return path.exists() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def _find_resumable_job_dir(outputs_root: Path, stem: str, preview_sec: int) -> Path | None:
    """Find the newest incomplete job directory for the same video and duration mode."""
    if not outputs_root.exists():
        return None
    prefix = f"{stem}_"
    candidates = sorted(
        (p for p in outputs_root.iterdir() if p.is_dir() and p.name.startswith(prefix)),
        key=lambda p: p.name,
        reverse=True,
    )
    for cand in candidates:
        if (cand / "job_meta.json").exists():
            continue
        cdir = cand / "_cache"
        if not cdir.is_dir():
            continue
        previews = list(cdir.glob("source_preview_*"))
        if preview_sec == 0:
            if previews:
                continue
        else:
            if not list(cdir.glob(f"source_preview_{preview_sec}s.*")):
                continue
        if (
            _file_has_data(cdir / "audio_48k.wav")
            or _file_has_data(cdir / "no_vocals_48k.wav")
            or (cdir / "whisper_segments.json").exists()
            or (cdir / "translated_segments.json").exists()
        ):
            return cand
    return None


def _save_segments_checkpoint(path: Path, detected_lang: str, segments: list[Segment]) -> None:
    """Atomically write segments checkpoint JSON so progress survives crashes or cancellation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "detected_language": detected_lang,
        "segments": [
            {
                "id": s.id,
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "translated_text": s.translated_text,
                "gender": s.gender,
                "role": s.role,
            }
            for s in segments
        ],
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _load_segments_checkpoint(path: Path) -> tuple[str, list[Segment]] | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        detected_lang = str(raw.get("detected_language") or "en")
        segs: list[Segment] = []
        for item in raw.get("segments") or []:
            raw_gender = "female" if item.get("gender") == "female" else "male"
            raw_role = str(item.get("role") or "")
            if raw_role not in CHARACTER_ROLES:
                raw_role = "female_1" if raw_gender == "female" else "male_1"
            segs.append(
                Segment(
                    id=int(item["id"]),
                    start=float(item["start"]),
                    end=float(item["end"]),
                    text=str(item.get("text", "")),
                    translated_text=str(item.get("translated_text", "")),
                    gender=raw_gender,
                    role=raw_role,  # type: ignore[arg-type]
                )
            )
        return (detected_lang, segs) if segs else None
    except Exception:
        return None


def run_dubbing_pipeline(
    video_path: Path,
    config: DubbingConfig,
    outputs_root: Path,
    log: Callable[[str], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> DubbingResult:
    """Execute the full local video-to-Ukrainian dubbing pipeline."""
    t0 = time.perf_counter()

    def emit(msg: str) -> None:
        if log:
            log(msg)

    def set_progress(frac: float, desc: str) -> None:
        if progress:
            progress(max(0.0, min(1.0, frac)), desc)

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Відеофайл не знайдено: {video_path}")

    if not has_audio_stream(video_path):
        raise RuntimeError("У вибраному відеофайлі немає аудіодоріжки.")

    stem = _safe_stem(video_path)
    preview_sec = int(config.preview_seconds or 0)
    resumed_dir = _find_resumable_job_dir(outputs_root, stem, preview_sec)
    if resumed_dir is not None:
        job_dir = resumed_dir
        emit(f"Знайдено незавершену обробку '{job_dir.name}' — продовжую з останнього чекпоінту!")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_dir = outputs_root / f"{stem}_{stamp}"
    cache_dir = job_dir / "_cache"
    work_dir = job_dir / "_work"
    cache_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Optional preview clip mode (process only first N seconds)
        effective_video = video_path
        if preview_sec > 0:
            preview_ext = video_path.suffix or ".mp4"
            preview_target = cache_dir / f"source_preview_{preview_sec}s{preview_ext}"
            if _file_has_data(preview_target):
                effective_video = preview_target
                emit(f"Використано збережений тестовий фрагмент ({preview_sec} с).")
            else:
                set_progress(0.02, f"Підготовка тестового фрагмента ({preview_sec} с)...")
                effective_video = trim_video_copy(video_path, preview_target, preview_sec)
                emit(f"Режим тестового фрагмента: обробляються перші {preview_sec} с.")

        # 1. Extract audio tracks without decoding video (reuse cached 48k WAV on resume)
        set_progress(0.04, "Витягнення аудіодоріжки (FFmpeg)...")
        emit(f"Вхідний файл: {video_path.name}")
        audio_streams = list_audio_streams(effective_video)
        if config.audio_stream_index is not None and 0 <= config.audio_stream_index < len(audio_streams):
            audio_idx = config.audio_stream_index
        else:
            audio_idx = pick_audio_stream_index(effective_video, config.source_language)

        if len(audio_streams) > 1:
            chosen = audio_streams[audio_idx]
            emit(
                f"Знайдено {len(audio_streams)} аудіодоріжок → вибрано #{audio_idx} "
                f"({chosen['language'] or 'und'}, {chosen['codec']}, {chosen['channels']}ch)"
            )

        audio_48k = cache_dir / "audio_48k.wav"
        if _file_has_data(audio_48k):
            emit("Використано збережену аудіодоріжку audio_48k.wav із чекпоінту.")
        else:
            audio_48k = extract_audio_wav(
                effective_video,
                audio_48k,
                sample_rate=48000,
                channels=2,
                audio_stream_index=audio_idx,
            )
            emit("Аудіодоріжку успішно витягнуто (відеопотік не перекодовується).")

        whisper_ckpt = cache_dir / "whisper_segments.json"
        trans_ckpt = cache_dir / "translated_segments.json"
        vocals_48k = cache_dir / "vocals_48k.wav"
        no_vocals_wav = cache_dir / "no_vocals_48k.wav"

        needs_demucs = (config.dubbing_mode == "demucs") or (
            config.voice_mode in ("holos_auto_clone", "fish_auto_clone")
        )
        demucs_cached = _file_has_data(no_vocals_wav) and _file_has_data(vocals_48k)
        need_run_demucs = needs_demucs and not demucs_cached
        has_segs_ckpt = (trans_ckpt.exists() or whisper_ckpt.exists())
        need_run_whisper = not has_segs_ckpt
        needs_local_gpu_before_translate = need_run_demucs or (
            need_run_whisper and config.asr_backend == "local_whisper"
        )

        # Remember active LM Studio model and temporarily free its VRAM only when local GPU Demucs / Whisper needs it
        resolved_lms_model = config.lmstudio_model
        if config.translation_backend == "local_lmstudio":
            resolved_lms_model = resolve_lmstudio_model(config.lmstudio_url, config.lmstudio_model)
            if resolved_lms_model:
                emit(f"Запам’ятано модель LM Studio для етапу перекладу: {resolved_lms_model}")
            if needs_local_gpu_before_translate:
                unload_lmstudio_models(log=emit)
        elif config.translation_backend == "local_ollama" and needs_local_gpu_before_translate:
            unload_ollama_model(config.ollama_model, config.ollama_url, log=emit)

        # Optional vocal separation BEFORE Whisper (runs for Demucs mode OR Auto Actor Voice Cloning!)
        background_wav = audio_48k
        if needs_demucs:
            if demucs_cached:
                emit("Використано збережені доріжки Demucs із чекпоінту — 0 с очікування!")
            else:
                set_progress(0.08, "Відділення голосів акторів від музики й шумів (Demucs GPU)...")
                separate_background_audio(
                    input_wav=audio_48k,
                    output_no_vocals_wav=no_vocals_wav,
                    output_vocals_wav=vocals_48k,
                    log=emit,
                )
            if config.dubbing_mode == "demucs" and _file_has_data(no_vocals_wav):
                background_wav = no_vocals_wav

        if _file_has_data(vocals_48k):
            whisper_input_wav = vocals_48k
            if need_run_whisper:
                emit("Очищену вокальну доріжку підготовлено для точного Whisper і клонування голосів.")
        else:
            audio_16k = work_dir / "audio_16k.wav"
            if need_run_whisper and not _file_has_data(audio_16k):
                audio_16k = extract_audio_wav(
                    effective_video,
                    audio_16k,
                    sample_rate=16000,
                    channels=1,
                    audio_stream_index=audio_idx,
                )
            whisper_input_wav = audio_16k

        # 2. Transcribe with faster-whisper on RTX 5070 (or restore from checkpoint!)
        loaded_ckpt = _load_segments_checkpoint(trans_ckpt) or _load_segments_checkpoint(whisper_ckpt)
        if loaded_ckpt is not None:
            detected_lang, segments = loaded_ckpt
            done_tr = sum(1 for s in segments if s.translated_text.strip())
            if done_tr > 0:
                emit(
                    f"Завантажено чекпоінт: {len(segments)} реплік ({detected_lang}), "
                    f"вже перекладено {done_tr}/{len(segments)} — пропускаю Whisper!"
                )
            else:
                emit(
                    f"Завантажено чекпоінт Whisper: {len(segments)} реплік ({detected_lang}) — "
                    "пропускаю розпізнавання!"
                )
        else:
            asr_desc = (
                f"Whisper API ({config.asr_api_model})"
                if config.asr_backend == "openai_compatible_asr"
                else f"Whisper GPU ({config.whisper_model})"
            )
            set_progress(0.22, f"Розпізнавання мовлення ({asr_desc})...")
            segments, detected_lang = transcribe_audio(
                audio_wav=whisper_input_wav,
                model_name=config.whisper_model,
                source_language=config.source_language,
                asr_backend=config.asr_backend,
                asr_api_url=config.asr_api_url,
                asr_api_key=config.asr_api_key,
                asr_api_model=config.asr_api_model,
                log=emit,
                progress_cb=lambda p: set_progress(0.22 + 0.24 * p, f"Розпізнавання мовлення ({asr_desc})..."),
            )
            if not segments:
                raise RuntimeError("Не вдалося розпізнати мовлення в аудіодоріжці.")

            if config.clone_skip_seconds > 0:
                kept = [s for s in segments if s.start >= config.clone_skip_seconds]
                if kept and len(kept) < len(segments):
                    skipped = len(segments) - len(kept)
                    for new_id, seg in enumerate(kept, start=1):
                        seg.id = new_id
                    segments = kept
                    emit(
                        f"Пропущено {skipped} реплік на початку "
                        f"(перші {int(config.clone_skip_seconds)} с — заставка/інтро)."
                    )
                elif not kept:
                    emit(
                        f"Увага: усі репліки починаються до {int(config.clone_skip_seconds)} с, "
                        "тому пропуск заставки для цього відео не застосовано."
                    )

            _save_segments_checkpoint(whisper_ckpt, detected_lang, segments)
            emit(f"Чекпоінт Whisper збережено ({len(segments)} реплік).")

        # 3. Translate (LM Studio / NLLB-200 / Ollama / Google Gemini / OpenAI-compatible API)
        if config.translation_backend == "gemini":
            backend_label = config.gemini_model
        elif config.translation_backend == "openai_compatible":
            backend_label = f"API ({config.openai_model})"
        elif config.translation_backend == "local_lmstudio":
            backend_label = f"LM Studio ({resolved_lms_model or 'auto'})"
        elif config.translation_backend == "local_ollama":
            backend_label = f"Ollama ({config.ollama_model})"
        else:
            backend_label = config.translation_backend

        if all(s.translated_text.strip() for s in segments):
            emit("Усі репліки вже перекладено (з чекпоінту) — переходжу одразу до озвучки!")
        else:
            set_progress(0.47, f"Переклад на українську ({backend_label})...")
            translate_segments(
                segments=segments,
                source_language=detected_lang,
                backend=config.translation_backend,
                api_key=config.gemini_api_key,
                gemini_model=config.gemini_model,
                lmstudio_url=config.lmstudio_url,
                lmstudio_model=resolved_lms_model,
                ollama_model=config.ollama_model,
                ollama_url=config.ollama_url,
                openai_api_url=config.openai_api_url,
                openai_api_key=config.openai_api_key,
                openai_model=config.openai_model,
                glossary=config.glossary,
                log=emit,
                progress_cb=lambda p: set_progress(0.47 + 0.20 * p, f"Переклад ({backend_label})..."),
                on_batch_done=lambda segs: _save_segments_checkpoint(trans_ckpt, detected_lang, segs),
            )
            _save_segments_checkpoint(trans_ckpt, detected_lang, segments)

        # Free LM Studio VRAM before GPU HolosTTS / Fish Speech stage
        if config.translation_backend == "local_lmstudio" and config.voice_mode.startswith(("holos_", "fish_")):
            unload_lmstudio_models(log=emit)

        srt_uk_path: Path | None = None
        srt_orig_path: Path | None = None
        if config.save_subtitles:
            srt_uk_path = write_srt(segments, job_dir / f"{stem}_uk.srt", translated=True)
            srt_orig_path = write_srt(segments, job_dir / f"{stem}_{detected_lang}.srt", translated=False)
            emit("Субтитри (.srt) збережено.")

        # 5. Synthesize Ukrainian speech
        set_progress(0.70, "Озвучення українською (TTS)...")
        actor_ref_source = vocals_48k if vocals_48k.exists() else audio_48k
        synthesize_segments(
            segments=segments,
            voice_mode=config.voice_mode,
            work_dir=work_dir / "tts",
            api_key=config.gemini_api_key,
            tts_api_url=config.tts_api_url,
            tts_api_key=config.tts_api_key,
            tts_api_model=config.tts_api_model,
            holos_male_voice=config.holos_male_voice,
            holos_male2_voice=config.holos_male2_voice,
            holos_female_voice=config.holos_female_voice,
            holos_female2_voice=config.holos_female2_voice,
            holos_clone_audio=config.holos_clone_audio,
            actor_source_wav=actor_ref_source,
            clone_skip_seconds=config.clone_skip_seconds,
            log=emit,
            progress_cb=lambda p: set_progress(0.70 + 0.18 * p, "Синтез української озвучки..."),
        )

        # 6. Timing sync & stereo mix
        set_progress(0.89, "Зведення звуку та синхронізація...")
        mixed_wav = build_mixed_audio(
            background_wav=background_wav,
            segments=segments,
            output_wav=job_dir / f"{stem}_dubbed_audio.wav",
            work_dir=work_dir / "mix",
            dubbing_mode=config.dubbing_mode,
            ducking_volume=config.ducking_volume,
            voice_gain=config.voice_gain,
            max_speedup=config.max_speedup,
            log=emit,
            progress_cb=lambda p: set_progress(0.89 + 0.06 * p, "Зведення аудіодоріжки..."),
        )

        # 7. Mux into final video without re-encoding video
        set_progress(0.96, "Збірка фінального відео (без перекодування)...")
        ext = ".mkv" if config.output_format == "mkv" else ".mp4"
        output_video = job_dir / f"{stem}_uk{ext}"
        mux_dubbed_video(
            input_video=effective_video,
            dubbed_audio_wav=mixed_wav,
            output_video=output_video,
            keep_original_track=config.keep_original_track,
            srt_uk_path=srt_uk_path,
            original_audio_index=audio_idx,
        )

        _save_job_state(
            job_dir=job_dir,
            stem=stem,
            source_video=effective_video,
            detected_lang=detected_lang,
            audio_idx=audio_idx,
            dubbing_mode=config.dubbing_mode,
            output_format=config.output_format,
            keep_original_track=config.keep_original_track,
            save_subtitles=config.save_subtitles,
            segments=segments,
            output_video=output_video,
        )

        elapsed = time.perf_counter() - t0
        set_progress(1.0, "Готово!")
        emit(f"Готово за {elapsed:.1f} с! Файл збережено: {output_video}")

        return DubbingResult(
            output_video=output_video,
            output_dir=job_dir,
            detected_language=detected_lang,
            mixed_audio_path=mixed_wav,
            segments=segments,
            srt_uk_path=srt_uk_path,
            srt_orig_path=srt_orig_path,
            elapsed_seconds=elapsed,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def redub_existing_job(
    job_dir: Path,
    edited_segments: list[Segment],
    voice_mode: str,
    dubbing_mode: str,
    ducking_volume: float,
    voice_gain: float = 1.10,
    max_speedup: float = 1.28,
    output_format: str = "mp4",
    keep_original_track: bool = True,
    api_key: str = "",
    tts_api_url: str = "https://api.openai.com/v1",
    tts_api_key: str = "",
    tts_api_model: str = "gpt-4o-mini-tts",
    holos_male_voice: str = "Speaker_42",
    holos_male2_voice: str = "Speaker_18",
    holos_female_voice: str = "Speaker_43",
    holos_female2_voice: str = "Speaker_30",
    holos_clone_audio: str | None = None,
    clone_skip_seconds: float = 15.0,
    log: Callable[[str], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> DubbingResult:
    """Re-synthesize and re-mux an existing job after editing lines/genders (skips Whisper & Gemini!)."""
    t0 = time.perf_counter()

    def emit(msg: str) -> None:
        if log:
            log(msg)

    def set_progress(frac: float, desc: str) -> None:
        if progress:
            progress(max(0.0, min(1.0, frac)), desc)

    meta, _ = load_job_state(job_dir)
    stem = meta["stem"]
    source_video = Path(meta["source_video"])
    detected_lang = meta.get("detected_language", "unknown")
    audio_idx = int(meta.get("audio_stream_index", 0))

    if not source_video.exists():
        raise FileNotFoundError(
            f"Оригінальне відео вже не знайдено за шляхом: {source_video}. "
            "Запустіть повну обробку на вкладці «Переклад відео»."
        )

    cache_dir = job_dir / "_cache"
    work_dir = job_dir / "_redub_work"
    cache_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        emit(f"Швидка переозвучка проєкту '{job_dir.name}' ({len(edited_segments)} реплік)...")
        set_progress(0.05, "Перевірка кешованого аудіофону...")

        audio_48k = cache_dir / "audio_48k.wav"
        if not audio_48k.exists():
            extract_audio_wav(
                source_video,
                audio_48k,
                sample_rate=48000,
                channels=2,
                audio_stream_index=audio_idx,
            )

        background_wav = audio_48k
        cached_vocals = cache_dir / "vocals_48k.wav"
        cached_no_vocals = cache_dir / "no_vocals_48k.wav"
        needs_demucs = (dubbing_mode == "demucs") or (
            voice_mode in ("holos_auto_clone", "fish_auto_clone")
        )
        if needs_demucs:
            if cached_no_vocals.exists() and (
                voice_mode not in ("holos_auto_clone", "fish_auto_clone") or cached_vocals.exists()
            ):
                emit("Використано кешовані доріжки Demucs — 0 с очікування!")
            else:
                set_progress(0.15, "Відділення голосу через Demucs GPU...")
                separate_background_audio(
                    input_wav=audio_48k,
                    output_no_vocals_wav=cached_no_vocals,
                    output_vocals_wav=cached_vocals,
                    log=emit,
                )
            if dubbing_mode == "demucs" and cached_no_vocals.exists():
                background_wav = cached_no_vocals

        # Update Ukrainian subtitles
        srt_uk_path = write_srt(edited_segments, job_dir / f"{stem}_uk.srt", translated=True)
        srt_orig_path = job_dir / f"{stem}_{detected_lang}.srt"
        if not srt_orig_path.exists():
            srt_orig_path = write_srt(edited_segments, srt_orig_path, translated=False)

        # Skip intro lines in synthesis/mixing when clone_skip_seconds > 0
        active_segments = edited_segments
        if clone_skip_seconds > 0:
            filtered = [s for s in edited_segments if s.start >= clone_skip_seconds]
            if filtered and len(filtered) < len(edited_segments):
                active_segments = filtered
                emit(
                    f"Пропущено {len(edited_segments) - len(filtered)} реплік на початку "
                    f"(перші {int(clone_skip_seconds)} с — заставка/інтро)."
                )
            elif not filtered:
                emit(
                    f"Увага: усі репліки починаються до {int(clone_skip_seconds)} с, "
                    "тому пропуск заставки не застосовано."
                )

        # Synthesize Ukrainian speech
        set_progress(0.30, "Озвучення оновлених реплік...")
        actor_ref_source = cached_vocals if cached_vocals.exists() else audio_48k
        synthesize_segments(
            segments=active_segments,
            voice_mode=voice_mode,
            work_dir=work_dir / "tts",
            api_key=api_key,
            tts_api_url=tts_api_url,
            tts_api_key=tts_api_key,
            tts_api_model=tts_api_model,
            holos_male_voice=holos_male_voice,
            holos_male2_voice=holos_male2_voice,
            holos_female_voice=holos_female_voice,
            holos_female2_voice=holos_female2_voice,
            holos_clone_audio=holos_clone_audio,
            actor_source_wav=actor_ref_source,
            clone_skip_seconds=clone_skip_seconds,
            log=emit,
            progress_cb=lambda p: set_progress(0.30 + 0.45 * p, "Озвучення оновлених реплік..."),
        )

        # Mix audio
        set_progress(0.78, "Зведення оновленої аудіодоріжки...")
        mixed_wav = build_mixed_audio(
            background_wav=background_wav,
            segments=active_segments,
            output_wav=job_dir / f"{stem}_dubbed_audio.wav",
            work_dir=work_dir / "mix",
            dubbing_mode=dubbing_mode,
            ducking_volume=ducking_volume,
            voice_gain=voice_gain,
            max_speedup=max_speedup,
            log=emit,
            progress_cb=lambda p: set_progress(0.78 + 0.12 * p, "Зведення звуку..."),
        )

        # Mux final video
        set_progress(0.92, "Перезбірка відео (без перекодування)...")
        ext = ".mkv" if output_format == "mkv" else ".mp4"
        output_video = job_dir / f"{stem}_uk_edited{ext}"
        mux_dubbed_video(
            input_video=source_video,
            dubbed_audio_wav=mixed_wav,
            output_video=output_video,
            keep_original_track=keep_original_track,
            srt_uk_path=srt_uk_path,
            original_audio_index=audio_idx,
        )

        _save_job_state(
            job_dir=job_dir,
            stem=stem,
            source_video=source_video,
            detected_lang=detected_lang,
            audio_idx=audio_idx,
            dubbing_mode=dubbing_mode,
            output_format=output_format,
            keep_original_track=keep_original_track,
            save_subtitles=True,
            segments=edited_segments,
            output_video=output_video,
        )

        elapsed = time.perf_counter() - t0
        set_progress(1.0, "Переозвучку завершено!")
        emit(f"Переозвучку завершено за {elapsed:.1f} с! Файл: {output_video}")

        return DubbingResult(
            output_video=output_video,
            output_dir=job_dir,
            detected_language=detected_lang,
            mixed_audio_path=mixed_wav,
            segments=edited_segments,
            srt_uk_path=srt_uk_path,
            srt_orig_path=srt_orig_path,
            elapsed_seconds=elapsed,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
