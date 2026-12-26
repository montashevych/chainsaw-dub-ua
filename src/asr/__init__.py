from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.models import Segment


def register_windows_cuda_dlls() -> None:
    """Lazy wrapper to register CUDA/cuDNN DLL paths only when local Whisper runs."""
    from src.asr.local_whisper import register_windows_cuda_dlls as _register

    _register()


def transcribe_audio(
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
    """Dispatch transcription lazily to local GPU Whisper or cloud Whisper API."""
    if asr_backend == "openai_compatible_asr":
        from src.asr.cloud_whisper import transcribe_audio_cloud_api

        return transcribe_audio_cloud_api(
            audio_wav=audio_wav,
            api_url=asr_api_url,
            api_key=asr_api_key,
            model_name=asr_api_model,
            source_language=source_language,
            log=log,
            progress_cb=progress_cb,
        )

    from src.asr.local_whisper import transcribe_audio_local

    return transcribe_audio_local(
        audio_wav=audio_wav,
        model_name=model_name,
        source_language=source_language,
        log=log,
        progress_cb=progress_cb,
    )


__all__ = ["register_windows_cuda_dlls", "transcribe_audio"]
