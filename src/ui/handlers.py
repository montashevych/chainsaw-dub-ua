from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import gradio as gr

from src.audio.ffmpeg import list_audio_streams, probe_media
from src.config import ENV_PATH, LOCAL_CACHE_ROOT, OUTPUTS_ROOT, save_env_secret
from src.models import (
    ASR_BACKENDS,
    CHARACTER_ROLE_LABELS,
    DUBBING_MODES,
    GEMINI_MODELS,
    HOLOS_FEMALE_VOICES,
    HOLOS_MALE_VOICES,
    SOURCE_LANGUAGES,
    TRANSLATION_BACKENDS,
    VOICE_MODES,
    WHISPER_MODELS,
    DubbingConfig,
    DubbingResult,
    Segment,
)
from src.pipeline import load_job_state, redub_existing_job, run_dubbing_pipeline
from src.translators import list_lmstudio_models, list_ollama_models
from src.tts import preview_holos_voice
from src.ui.styles import (
    _dir_size_bytes,
    _format_size,
    _format_time,
    _get_header_html,
    _get_system_info_md,
    _render_progress_html,
    _render_run_stats_md,
)

AUTO_TRACK_LABEL = "Авто (за вибраною мовою)"
AUTO_LMSTUDIO_MODEL = "Авто (найкраща завантажена LLM)"

PREVIEW_DURATION_OPTIONS: dict[str, int] = {
    "Увесь фільм": 0,
    "60 с": 60,
    "120 с": 120,
    "180 с": 180,
    "300 с": 300,
}

def _save_api_key(api_key: str) -> tuple[str, str]:
    cleaned = (api_key or "").strip()
    if not cleaned:
        return "Вставте Gemini API-ключ перед збереженням.", _get_header_html()
    save_env_secret("GEMINI_API_KEY", cleaned)
    return "Ключ збережено локально у `.env`.", _get_header_html()


def _test_api_key(api_key: str, model_name: str) -> str:
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return "Спочатку вставте ключ із Google AI Studio."
    try:
        from src.translators import make_genai_client

        client = make_genai_client(key)
        resp = client.models.generate_content(
            model=model_name,
            contents="Відповідай одним словом: ОК",
        )
        reply = (resp.text or "").strip()
        return f"Ключ працює! Модель `{model_name}` відповіла: «{reply[:40]}»"
    except Exception as exc:
        return f"Помилка перевірки ключа: {exc}"


def _resolve_video_input(uploaded_file: str | None, local_path_text: str | None) -> str | None:
    cleaned = (local_path_text or "").strip().strip('"').strip("'")
    if cleaned and Path(cleaned).is_file():
        return cleaned
    if uploaded_file and Path(uploaded_file).is_file():
        return uploaded_file
    return None


def inspect_uploaded_video(video_file: str | None, local_path_text: str | None = None):
    """Probe dropped or pasted video file immediately and populate audio track selector."""
    resolved = _resolve_video_input(video_file, local_path_text)
    if not resolved:
        return (
            "Вставте шлях до фільму або перетягніть відеофайл — одразу покажу тривалість, кодек і аудіодоріжки.",
            gr.update(choices=[AUTO_TRACK_LABEL], value=AUTO_TRACK_LABEL),
        )

    path = Path(resolved)
    try:
        info = probe_media(path)
        streams = list_audio_streams(path)
        v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)
        fsize = _format_size(path.stat().st_size)

        if v_streams:
            vs = v_streams[0]
            v_desc = f"{vs.get('width', '?')}×{vs.get('height', '?')} ({vs.get('codec_name', '?')})"
        else:
            v_desc = "немає відеопотоку"

        if not streams:
            return (
                f"**Файл:** `{path.name}` ({fsize}) · **Відео:** {v_desc} · **Увага:** аудіодоріжок не знайдено!",
                gr.update(choices=[AUTO_TRACK_LABEL], value=AUTO_TRACK_LABEL),
            )

        track_choices = [AUTO_TRACK_LABEL]
        for s in streams:
            lang = s["language"] or "und"
            title = f" — {s['title']}" if s["title"] else ""
            track_choices.append(
                f"#{s['audio_index']}: {lang} ({s['codec']}, {s['channels']}ch){title}"
            )

        summary = (
            f"**Файл:** `{path.name}` ({fsize}) · **Тривалість:** `{_format_time(dur)}` · "
            f"**Відео:** {v_desc} · **Аудіодоріжок:** `{len(streams)}`"
        )
        return summary, gr.update(choices=track_choices, value=AUTO_TRACK_LABEL)
    except Exception:
        return (
            f"**Файл:** `{path.name}` ({_format_size(path.stat().st_size)}) — готовий до обробки.",
            gr.update(choices=[AUTO_TRACK_LABEL], value=AUTO_TRACK_LABEL),
        )


def _parse_audio_track_choice(label: str | None) -> int | None:
    if not label or not label.startswith("#"):
        return None
    try:
        return int(label.split(":", 1)[0][1:])
    except ValueError:
        return None


def _segments_to_rows(segments: list[Segment]) -> list[list]:
    return [
        [
            seg.id,
            f"{_format_time(seg.start)}–{_format_time(seg.end)}",
            CHARACTER_ROLE_LABELS.get(seg.role, "Жін. 1" if seg.gender == "female" else "Чол. 1"),
            seg.text,
            seg.translated_text,
        ]
        for seg in segments
    ]


def _list_saved_jobs() -> list[Path]:
    jobs = []
    if OUTPUTS_ROOT.exists():
        for entry in sorted(OUTPUTS_ROOT.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "job_meta.json").exists():
                jobs.append(entry)
    return jobs


def _job_choices() -> list[str]:
    return [p.name for p in _list_saved_jobs()]


def _get_history_rows() -> list[list]:
    rows = []
    for jdir in _list_saved_jobs():
        try:
            meta = json.loads((jdir / "job_meta.json").read_text(encoding="utf-8"))
            out_path = Path(meta.get("output_video", ""))
            rows.append(
                [
                    jdir.name,
                    meta.get("detected_language", "?"),
                    "Demucs" if meta.get("dubbing_mode") == "demucs" else "Закадровий",
                    meta.get("segments_count", 0),
                    meta.get("updated_at", ""),
                    out_path.name if out_path.name else "—",
                ]
            )
        except Exception:
            continue
    return rows

def _open_path_in_os(target_path: str | Path, fallback_dir: Path = OUTPUTS_ROOT) -> str:
    target = Path(target_path) if target_path else fallback_dir
    if not target.exists():
        target = fallback_dir
    try:
        if os.name == "nt":
            os.startfile(str(target))
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return f"Відкрито: `{target.name}`"
    except Exception as exc:
        return f"Не вдалося відкрити: {exc}"


def _clean_old_caches() -> tuple[str, str]:
    freed = 0
    for jdir in _list_saved_jobs():
        cdir = jdir / "_cache"
        if cdir.exists():
            freed += _dir_size_bytes(cdir)
            shutil.rmtree(cdir, ignore_errors=True)
    return f"Очищено кеш переозвучки: звільнено {_format_size(freed)}.", _get_system_info_md()


# --- Contextual Panel Toggles ---

def _toggle_provider_panels(backend_label: str, voice_label: str):
    backend = TRANSLATION_BACKENDS[backend_label]
    voice = VOICE_MODES[voice_label]
    show_lmstudio = backend == "local_lmstudio"
    show_gemini = (backend == "gemini") or (voice == "gemini_tts")
    show_ollama = backend == "local_ollama"
    show_openai_llm = backend == "openai_compatible"
    show_cloud_tts = voice in ("openai_tts", "elevenlabs_tts", "azure_tts", "gcloud_tts")
    show_auto_clone_tip = voice == "holos_auto_clone"
    show_holos_studio = voice in ("holos_auto", "holos_male", "holos_female")
    show_holos_clone_upload = voice == "holos_clone"
    return (
        gr.update(visible=show_lmstudio),
        gr.update(visible=show_gemini),
        gr.update(visible=show_ollama),
        gr.update(visible=show_openai_llm),
        gr.update(visible=show_cloud_tts),
        gr.update(visible=show_auto_clone_tip),
        gr.update(visible=show_holos_studio),
        gr.update(visible=show_holos_clone_upload),
    )


def _toggle_asr_panel(asr_backend_label: str):
    is_cloud = ASR_BACKENDS[asr_backend_label] == "openai_compatible_asr"
    return (
        gr.update(visible=not is_cloud),
        gr.update(visible=is_cloud),
    )


def _on_dubbing_mode_change(dubbing_mode_label: str):
    """Set a smart default background volume when switching Voiceover <-> Demucs."""
    mode = DUBBING_MODES[dubbing_mode_label]
    return gr.update(value=85 if mode == "demucs" else 18)


def _refresh_lmstudio_models(lmstudio_url: str):
    models = list_lmstudio_models(lmstudio_url)
    if models:
        choices = [AUTO_LMSTUDIO_MODEL] + models
        return (
            gr.update(choices=choices, value=models[0]),
            f"LM Studio підключено! Пріоритетна модель: **`{models[0]}`**",
        )
    return (
        gr.update(choices=[AUTO_LMSTUDIO_MODEL], value=AUTO_LMSTUDIO_MODEL),
        f"LM Studio не відповідає на `{lmstudio_url}`. Відкрийте LM Studio → **Model Server** → увімкніть **Status: Running**.",
    )


def _refresh_ollama_models():
    models = list_ollama_models()
    if models:
        return (
            gr.update(choices=models, value=models[0]),
            f"Знайдено локальні моделі Ollama: `{'`, `'.join(models)}`",
        )
    return (
        gr.update(choices=["gemma3:12b", "qwen2.5:14b", "qwen3:8b"], value="gemma3:12b"),
        "У Ollama ще не завантажено жодної моделі (або Ollama не запущена).",
    )


def _preview_male_voice(male_label: str):
    vid = HOLOS_MALE_VOICES[male_label]
    wav = preview_holos_voice(
        vid,
        sample_text="Вітаю! Це чоловічий студійний голос HolosTTS для перекладу вашого відео.",
    )
    return gr.update(value=str(wav), visible=True)


def _preview_female_voice(female_label: str):
    vid = HOLOS_FEMALE_VOICES[female_label]
    wav = preview_holos_voice(
        vid,
        sample_text="Привіт! Це жіночий студійний голос HolosTTS. Звучить живо й без акценту.",
    )
    return gr.update(value=str(wav), visible=True)


def _preview_cloned_voice(clone_audio_path: str | None):
    if not clone_audio_path:
        raise gr.Error("Спочатку завантажте 5–15 с чистого аудіо для клонування голосу.")
    wav = preview_holos_voice(
        "Speaker_42",
        sample_text="Привіт! Це тест клонованого українського голосу з вашого аудіозразка.",
        clone_audio_path=clone_audio_path,
    )
    return gr.update(value=str(wav), visible=True)


# --- Quick Presets ---

def _voice_label_by_key(key: str) -> str:
    return next((label for label, val in VOICE_MODES.items() if val == key), list(VOICE_MODES.keys())[0])


def _apply_preset_cinema_clone():
    return (
        list(DUBBING_MODES.keys())[1],  # Demucs full dubbing
        _voice_label_by_key("holos_auto_clone"),
        list(WHISPER_MODELS.keys())[1], # large-v3
        115,
        85,
        "mp4",
        "Пресет: **Кіно / Дорама / Аніме** — повний дубляж Demucs + **авто-клонування 2 голосів (Чол.+Жін.)** + `Whisper large-v3`.",
    )


def _apply_preset_voiceover_studio():
    return (
        list(DUBBING_MODES.keys())[0],  # Voiceover
        _voice_label_by_key("holos_auto"),
        list(WHISPER_MODELS.keys())[0], # large-v3-turbo
        115,
        18,
        "mp4",
        "Пресет: **Швидкий закадровий** — 2 студійні голоси HolosTTS + притишення оригіналу до 18% + `large-v3-turbo`.",
    )


def process_video_stream(
    video_file: str | None,
    local_path_text: str | None,
    preview_duration_label: str,
    translation_backend_label: str,
    lmstudio_url: str,
    lmstudio_model: str,
    api_key: str,
    save_key: bool,
    ollama_model: str,
    openai_url: str,
    openai_key: str,
    openai_model: str,
    source_lang_label: str,
    audio_track_label: str,
    dubbing_mode_label: str,
    voice_mode_label: str,
    tts_url: str,
    tts_key: str,
    tts_model: str,
    clone_skip_seconds: int,
    holos_male_label: str,
    holos_male2_label: str,
    holos_female_label: str,
    holos_female2_label: str,
    holos_clone_audio: str | None,
    voice_volume_percent: int,
    ducking_percent: int,
    asr_backend_label: str,
    whisper_model_label: str,
    asr_url: str,
    asr_key: str,
    asr_model: str,
    gemini_model: str,
    max_speedup: float,
    output_format: str,
    keep_original_track: bool,
    save_subtitles: bool,
    glossary: str,
    progress=gr.Progress(),
):
    resolved_video = _resolve_video_input(video_file, local_path_text)
    if not resolved_video:
        raise gr.Error("Спочатку вставте шлях до відеофайлу або перетягніть його у вікно.")

    backend = TRANSLATION_BACKENDS[translation_backend_label]
    voice = VOICE_MODES[voice_mode_label]
    asr_backend = ASR_BACKENDS[asr_backend_label]
    needs_gemini_key = (backend == "gemini") or (voice == "gemini_tts")

    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if needs_gemini_key and not key:
        raise gr.Error(
            "Для обраного режиму потрібен Gemini API-ключ із Google AI Studio. "
            "Або перемкніть «Двигун перекладу» на «LM Studio» чи «NLLB-200»."
        )

    eff_openai_key = (openai_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if backend == "openai_compatible" and not eff_openai_key:
        raise gr.Error(
            "Для OpenAI-сумісного API (OpenAI / OpenRouter / DeepSeek / Groq) введіть API-ключ "
            "або перемкніть переклад на локальний LM Studio."
        )

    eff_tts_key = (tts_key or "").strip() or os.environ.get("TTS_API_KEY", "").strip()
    if voice in ("openai_tts", "elevenlabs_tts", "azure_tts", "gcloud_tts") and not eff_tts_key:
        raise gr.Error(
            "Для обраної хмарної озвучки (Azure / Google Cloud / OpenAI / ElevenLabs) введіть TTS API-ключ "
            "або перемкніть озвучку на локальний HolosTTS."
        )

    eff_asr_key = (asr_key or "").strip() or os.environ.get("ASR_API_KEY", "").strip()
    if asr_backend == "openai_compatible_asr" and not eff_asr_key:
        raise gr.Error(
            "Для хмарного Whisper API (Groq / OpenAI) введіть ASR API-ключ "
            "або перемкніть розпізнавання на локальний GPU (faster-whisper)."
        )

    if voice == "holos_clone" and not holos_clone_audio:
        raise gr.Error("Для режиму клонування з власного зразка завантажте 5–15 с чистого аудіо.")

    if save_key:
        if key:
            _save_api_key(key)
        if eff_openai_key:
            save_env_secret("OPENAI_API_KEY", eff_openai_key)
        if eff_tts_key:
            save_env_secret("TTS_API_KEY", eff_tts_key)
        if eff_asr_key:
            save_env_secret("ASR_API_KEY", eff_asr_key)

    chosen_lms_model = "" if (not lmstudio_model or lmstudio_model == AUTO_LMSTUDIO_MODEL) else lmstudio_model.strip()
    preview_seconds = PREVIEW_DURATION_OPTIONS.get(preview_duration_label, 0)

    config = DubbingConfig(
        gemini_api_key=key,
        asr_backend=asr_backend,
        asr_api_url=(asr_url or "https://api.groq.com/openai/v1").strip(),
        asr_api_key=eff_asr_key,
        asr_api_model=(asr_model or "whisper-large-v3-turbo").strip(),
        translation_backend=backend,
        lmstudio_url=(lmstudio_url or "http://127.0.0.1:1234").strip(),
        lmstudio_model=chosen_lms_model,
        ollama_model=(ollama_model or "gemma3:12b").strip(),
        openai_api_url=(openai_url or "https://api.openai.com/v1").strip(),
        openai_api_key=eff_openai_key,
        openai_model=(openai_model or "gpt-4o-mini").strip(),
        tts_api_url=(tts_url or "https://api.openai.com/v1").strip(),
        tts_api_key=eff_tts_key,
        tts_api_model=(tts_model or "gpt-4o-mini-tts").strip(),
        source_language=SOURCE_LANGUAGES[source_lang_label],
        audio_stream_index=_parse_audio_track_choice(audio_track_label),
        whisper_model=WHISPER_MODELS[whisper_model_label],
        gemini_model=gemini_model,
        dubbing_mode=DUBBING_MODES[dubbing_mode_label],
        voice_mode=voice,
        holos_male_voice=HOLOS_MALE_VOICES[holos_male_label],
        holos_male2_voice=HOLOS_MALE_VOICES[holos_male2_label],
        holos_female_voice=HOLOS_FEMALE_VOICES[holos_female_label],
        holos_female2_voice=HOLOS_FEMALE_VOICES[holos_female2_label],
        holos_clone_audio=holos_clone_audio,
        clone_skip_seconds=float(clone_skip_seconds or 0),
        ducking_volume=max(0.0, min(1.0, ducking_percent / 100.0)),
        voice_gain=max(0.3, min(2.5, voice_volume_percent / 100.0)),
        max_speedup=float(max_speedup),
        output_format="mkv" if output_format == "mkv" else "mp4",
        keep_original_track=bool(keep_original_track),
        save_subtitles=bool(save_subtitles),
        glossary=glossary or "",
        preview_seconds=preview_seconds,
    )

    events: queue.Queue[tuple[str, object]] = queue.Queue()
    t_start = time.perf_counter()
    current_pct = 0
    current_desc = "Підготовка..."
    video_name = Path(resolved_video).name
    logs: list[str] = [f"[{_format_time(0.0)}] Старт обробки: {video_name}"]

    def worker() -> None:
        try:
            res = run_dubbing_pipeline(
                video_path=Path(resolved_video),
                config=config,
                outputs_root=OUTPUTS_ROOT,
                log=lambda m: events.put(("log", m)),
                progress=lambda f, d: events.put(("prog", (f, d))),
            )
            events.put(("done", res))
        except Exception as exc:
            events.put(("error", exc))

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    status_html_val = _render_progress_html("running", current_pct, current_desc, 0.0)
    run_stats_val = _render_run_stats_md(
        video_name=video_name,
        preview_label=preview_duration_label,
        backend_label=translation_backend_label,
        voice_label=voice_mode_label,
        elapsed_s=0.0,
        stage_desc=current_desc,
    )
    yield (
        status_html_val,
        None,
        gr.update(value=None, visible=False),
        run_stats_val,
        None,
        "\n".join(logs),
        [],
        "",
        "",
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )

    final_result: DubbingResult | None = None
    final_error: Exception | None = None

    while True:
        try:
            kind, payload = events.get(timeout=0.25)
        except queue.Empty:
            if not t.is_alive():
                break
            continue

        elapsed_s = time.perf_counter() - t_start
        if kind == "log":
            msg = str(payload)
            logs.append(f"[{_format_time(elapsed_s)}] {msg}")
            print(f"[Chainsaw Dub UA] {msg}", flush=True)
        elif kind == "prog":
            frac, desc = payload  # type: ignore[misc]
            current_pct = max(0, min(100, int(frac * 100)))
            current_desc = str(desc)
        elif kind == "done":
            final_result = payload  # type: ignore[assignment]
            break
        elif kind == "error":
            final_error = payload  # type: ignore[assignment]
            break

        status_html_val = _render_progress_html("running", current_pct, current_desc, elapsed_s)
        run_stats_val = _render_run_stats_md(
            video_name=video_name,
            preview_label=preview_duration_label,
            backend_label=translation_backend_label,
            voice_label=voice_mode_label,
            elapsed_s=elapsed_s,
            stage_desc=current_desc,
        )
        yield (
            status_html_val,
            gr.update(),
            gr.update(),
            run_stats_val,
            gr.update(),
            "\n".join(logs),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )

    if final_error is not None:
        elapsed_s = time.perf_counter() - t_start
        logs.append(f"[{_format_time(elapsed_s)}] ПОМИЛКА: {final_error}")
        err_html = _render_progress_html("error", current_pct, f"Помилка: {final_error}", elapsed_s)
        err_stats = _render_run_stats_md(
            video_name=video_name,
            preview_label=preview_duration_label,
            backend_label=translation_backend_label,
            voice_label=voice_mode_label,
            elapsed_s=elapsed_s,
            stage_desc=f"Помилка: {final_error}",
        )
        yield (
            err_html,
            gr.update(),
            gr.update(),
            err_stats,
            gr.update(),
            "\n".join(logs),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )
        raise gr.Error(str(final_error))

    assert final_result is not None
    rows = _segments_to_rows(final_result.segments)
    download_files = [str(final_result.output_video)]
    if final_result.srt_uk_path and final_result.srt_uk_path.exists():
        download_files.append(str(final_result.srt_uk_path))
    if final_result.srt_orig_path and final_result.srt_orig_path.exists():
        download_files.append(str(final_result.srt_orig_path))

    is_mp4 = final_result.output_video.suffix.lower() == ".mp4"
    preview_video = str(final_result.output_video) if is_mp4 else None
    # Show fallback audio player ONLY for MKV (for MP4 audio is already baked inside video_output!)
    audio_update = (
        gr.update(value=str(final_result.mixed_audio_path), visible=True)
        if (not is_mp4 and final_result.mixed_audio_path and final_result.mixed_audio_path.exists())
        else gr.update(value=None, visible=False)
    )

    choices = _job_choices()
    job_name = final_result.output_dir.name
    done_html = _render_progress_html(
        "done",
        100,
        f"Готово! Реплік: {len(final_result.segments)} · {final_result.output_video.name}",
        final_result.elapsed_seconds,
    )
    done_stats = _render_run_stats_md(
        video_name=video_name,
        preview_label=preview_duration_label,
        backend_label=translation_backend_label,
        voice_label=voice_mode_label,
        elapsed_s=final_result.elapsed_seconds,
        stage_desc="Завершено",
        segments=final_result.segments,
        detected_lang=final_result.detected_language,
    )

    yield (
        done_html,
        preview_video,
        audio_update,
        done_stats,
        download_files,
        "\n".join(logs),
        rows,
        str(final_result.output_dir),
        str(final_result.output_video),
        gr.update(choices=choices, value=job_name),
        rows,
        _get_history_rows(),
        _get_system_info_md(),
    )

def load_job_into_editor(job_name: str | None):
    if not job_name:
        return "Виберіть проєкт зі списку.", []
    jdir = OUTPUTS_ROOT / job_name
    try:
        meta, segs = load_job_state(jdir)
        info = (
            f"Завантажено **`{job_name}`** · Мова: `{meta.get('detected_language')}` · "
            f"Реплік: `{len(segs)}` · Можна правити текст, наголоси (`+`), гучність або перемкнути голос і перезібрати за секунди."
        )
        return info, _segments_to_rows(segs)
    except Exception as exc:
        return f"Помилка завантаження: {exc}", []


def _parse_edited_table(table_data, original_segments: list[Segment]) -> list[Segment]:
    if hasattr(table_data, "values"):
        rows = table_data.values.tolist()
    else:
        rows = list(table_data or [])

    by_id = {s.id: s for s in original_segments}
    updated: list[Segment] = []

    for row in rows:
        if len(row) < 5:
            continue
        try:
            seg_id = int(row[0])
        except (ValueError, TypeError):
            continue
        orig = by_id.get(seg_id)
        if orig is None:
            continue
        role_raw = str(row[2]).strip().lower()
        is_female = any(tok in role_raw for tok in ("жін", "fem", "f", "пол"))
        is_second = "2" in role_raw
        if is_female:
            role = "female_2" if is_second else "female_1"
            gender = "female"
        else:
            role = "male_2" if is_second else "male_1"
            gender = "male"
        uk_text = str(row[4]).strip()
        updated.append(
            Segment(
                id=orig.id,
                start=orig.start,
                end=orig.end,
                text=orig.text,
                translated_text=uk_text,
                gender=gender,
                role=role,
            )
        )

    return updated


def run_redub_from_editor(
    job_name: str | None,
    edited_table,
    voice_mode_label: str,
    clone_skip_seconds: int,
    holos_male_label: str,
    holos_male2_label: str,
    holos_female_label: str,
    holos_female2_label: str,
    holos_clone_audio: str | None,
    dubbing_mode_label: str,
    voice_volume_percent: int,
    ducking_percent: int,
    max_speedup: float,
    output_format: str,
    keep_original_track: bool,
    api_key: str,
    tts_url: str,
    tts_key: str,
    tts_model: str,
    progress=gr.Progress(),
):
    if not job_name:
        raise gr.Error("Спочатку виберіть і завантажте проєкт.")

    jdir = OUTPUTS_ROOT / job_name
    _, original_segs = load_job_state(jdir)
    edited_segs = _parse_edited_table(edited_table, original_segs)
    if not edited_segs:
        raise gr.Error("Таблиця перекладу порожня.")

    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    eff_tts_key = (tts_key or "").strip() or os.environ.get("TTS_API_KEY", "").strip()
    logs: list[str] = []

    def add_log(msg: str) -> None:
        logs.append(msg)
        print(f"[Chainsaw Dub UA ReDub] {msg}", flush=True)

    result = redub_existing_job(
        job_dir=jdir,
        edited_segments=edited_segs,
        voice_mode=VOICE_MODES[voice_mode_label],
        dubbing_mode=DUBBING_MODES[dubbing_mode_label],
        ducking_volume=max(0.0, min(1.0, ducking_percent / 100.0)),
        voice_gain=max(0.3, min(2.5, voice_volume_percent / 100.0)),
        max_speedup=float(max_speedup),
        output_format="mkv" if output_format == "mkv" else "mp4",
        keep_original_track=bool(keep_original_track),
        api_key=key,
        tts_api_url=(tts_url or "https://api.openai.com/v1").strip(),
        tts_api_key=eff_tts_key,
        tts_api_model=(tts_model or "gpt-4o-mini-tts").strip(),
        holos_male_voice=HOLOS_MALE_VOICES[holos_male_label],
        holos_male2_voice=HOLOS_MALE_VOICES[holos_male2_label],
        holos_female_voice=HOLOS_FEMALE_VOICES[holos_female_label],
        holos_female2_voice=HOLOS_FEMALE_VOICES[holos_female2_label],
        holos_clone_audio=holos_clone_audio,
        clone_skip_seconds=float(clone_skip_seconds or 0),
        log=add_log,
        progress=lambda f, d: progress(f, desc=d),
    )

    files = [str(result.output_video)]
    if result.srt_uk_path and result.srt_uk_path.exists():
        files.append(str(result.srt_uk_path))

    is_mp4 = result.output_video.suffix.lower() == ".mp4"
    preview_vid = str(result.output_video) if is_mp4 else None
    audio_upd = (
        gr.update(value=str(result.mixed_audio_path), visible=True)
        if (not is_mp4 and result.mixed_audio_path)
        else gr.update(value=None, visible=False)
    )
    status = f"**Переозвучено за {result.elapsed_seconds:.1f} с!** Файл: `{result.output_video.name}`"

    return (
        status,
        preview_vid,
        audio_upd,
        files,
        "\n".join(logs),
        _get_history_rows(),
    )
