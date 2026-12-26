from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.models import Segment


def preview_holos_voice(
    voice_name: str,
    sample_text: str = "Привіт! Ось так звучить мій живий український голос для перекладу відео.",
    clone_audio_path: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Lazy wrapper for HolosTTS voice preview."""
    from src.tts.holos import preview_holos_voice as _preview

    return _preview(
        voice_name=voice_name,
        sample_text=sample_text,
        clone_audio_path=clone_audio_path,
        output_dir=output_dir,
    )


def synthesize_segments(
    segments: list[Segment],
    voice_mode: str,
    work_dir: Path,
    api_key: str = "",
    tts_api_url: str = "https://api.openai.com/v1",
    tts_api_key: str = "",
    tts_api_model: str = "gpt-4o-mini-tts",
    holos_male_voice: str = "Speaker_42",
    holos_male2_voice: str = "Speaker_18",
    holos_female_voice: str = "Speaker_43",
    holos_female2_voice: str = "Speaker_30",
    holos_clone_audio: str | None = None,
    actor_source_wav: Path | None = None,
    clone_skip_seconds: float = 15.0,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Segment]:
    """Dispatch TTS lazily so only the active speech engine is imported."""
    work_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        if log:
            log(msg)

    if not segments:
        return segments

    if voice_mode.startswith("holos_"):
        from src.tts.holos import _synthesize_holos_all

        _synthesize_holos_all(
            segments=segments,
            voice_mode=voice_mode,
            work_dir=work_dir,
            male_voice=holos_male_voice,
            male2_voice=holos_male2_voice,
            female_voice=holos_female_voice,
            female2_voice=holos_female2_voice,
            clone_audio_path=holos_clone_audio,
            actor_source_wav=actor_source_wav,
            clone_skip_seconds=clone_skip_seconds,
            log=log,
            progress_cb=progress_cb,
        )
    elif voice_mode == "gemini_tts":
        from src.tts.gemini import _synthesize_gemini_tts_all

        emit(f"Озвучення {len(segments)} реплік через Google Gemini TTS...")
        _synthesize_gemini_tts_all(
            segments=segments,
            api_key=api_key,
            work_dir=work_dir,
            log=log,
            progress_cb=progress_cb,
        )
    elif voice_mode == "azure_tts":
        from src.tts.cloud_api import _synthesize_azure_tts_all

        _synthesize_azure_tts_all(
            segments=segments,
            api_url=tts_api_url,
            api_key=tts_api_key,
            work_dir=work_dir,
            log=log,
            progress_cb=progress_cb,
        )
    elif voice_mode == "gcloud_tts":
        from src.tts.cloud_api import _synthesize_gcloud_tts_all

        _synthesize_gcloud_tts_all(
            segments=segments,
            api_key=tts_api_key,
            model=tts_api_model,
            work_dir=work_dir,
            log=log,
            progress_cb=progress_cb,
        )
    elif voice_mode == "openai_tts":
        from src.tts.cloud_api import _synthesize_openai_tts_all

        _synthesize_openai_tts_all(
            segments=segments,
            api_url=tts_api_url,
            api_key=tts_api_key,
            model=tts_api_model,
            work_dir=work_dir,
            log=log,
            progress_cb=progress_cb,
        )
    elif voice_mode == "elevenlabs_tts":
        from src.tts.cloud_api import _synthesize_elevenlabs_tts_all

        _synthesize_elevenlabs_tts_all(
            segments=segments,
            api_key=tts_api_key,
            model=tts_api_model,
            work_dir=work_dir,
            log=log,
            progress_cb=progress_cb,
        )
    else:
        from src.tts.edge import _run_coro_safely, _synthesize_edge_all

        emit(f"Озвучення {len(segments)} реплік українською (Edge TTS: {voice_mode})...")
        _run_coro_safely(
            _synthesize_edge_all(
                segments=segments,
                voice_mode=voice_mode,
                work_dir=work_dir,
                progress_cb=progress_cb,
            )
        )

    emit("Синтез усіх реплік завершено.")
    return segments


__all__ = ["preview_holos_voice", "synthesize_segments"]
