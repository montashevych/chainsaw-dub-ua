from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.audio.ffmpeg import (
    convert_to_wav,
    extract_audio_wav,
    get_ffmpeg_bins,
    get_media_duration,
    has_audio_stream,
    list_audio_streams,
    mux_dubbed_video,
    pick_audio_stream_index,
    probe_media,
    trim_video_copy,
)
from src.audio.mixer import build_mixed_audio


def separate_background_audio(
    input_wav: Path,
    output_no_vocals_wav: Path,
    model_name: str = "htdemucs",
    output_vocals_wav: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Lazy-load Demucs separator only when vocal separation is requested."""
    from src.audio.separator import separate_background_audio as _separate

    return _separate(
        input_wav=input_wav,
        output_no_vocals_wav=output_no_vocals_wav,
        model_name=model_name,
        output_vocals_wav=output_vocals_wav,
        log=log,
    )


__all__ = [
    "build_mixed_audio",
    "convert_to_wav",
    "extract_audio_wav",
    "get_ffmpeg_bins",
    "get_media_duration",
    "has_audio_stream",
    "list_audio_streams",
    "mux_dubbed_video",
    "pick_audio_stream_index",
    "probe_media",
    "separate_background_audio",
    "trim_video_copy",
]
