from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Tuple


_CACHED_BINS: tuple[str, str] | None = None


def get_ffmpeg_bins() -> Tuple[str, str]:
    """Return paths to (ffmpeg, ffprobe), initializing static-ffmpeg if not in PATH."""
    global _CACHED_BINS
    if _CACHED_BINS is not None:
        return _CACHED_BINS

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")

    if not ffmpeg or not ffprobe:
        try:
            import static_ffmpeg

            static_ffmpeg.add_paths()
            ffmpeg = shutil.which("ffmpeg")
            ffprobe = shutil.which("ffprobe")
        except Exception:
            pass

    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg не знайдено. Встановіть static-ffmpeg або додайте ffmpeg у системний PATH."
        )
    if not ffprobe:
        ffprobe = ffmpeg  # fallback only if probe not needed; normally static_ffmpeg provides both

    _CACHED_BINS = (ffmpeg, ffprobe)
    return _CACHED_BINS


def _run(cmd: list[str], error_context: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"{error_context}:\n{tail}")
    return result


def probe_media(video_path: Path) -> dict:
    """Return ffprobe JSON info for a media file."""
    _, ffprobe = get_ffmpeg_bins()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = _run(cmd, "Не вдалося прочитати метадані відеофайлу")
    return json.loads(res.stdout)


def get_media_duration(video_path: Path) -> float:
    info = probe_media(video_path)
    duration_str = info.get("format", {}).get("duration")
    if duration_str:
        return float(duration_str)
    for stream in info.get("streams", []):
        if "duration" in stream:
            return float(stream["duration"])
    return 0.0


def has_audio_stream(video_path: Path) -> bool:
    info = probe_media(video_path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def list_audio_streams(video_path: Path) -> list[dict]:
    """Return metadata for all audio streams in a video file."""
    info = probe_media(video_path)
    streams = []
    audio_idx = 0
    for s in info.get("streams", []):
        if s.get("codec_type") == "audio":
            tags = s.get("tags") or {}
            streams.append(
                {
                    "audio_index": audio_idx,
                    "codec": s.get("codec_name", "unknown"),
                    "channels": int(s.get("channels", 2) or 2),
                    "language": (tags.get("language") or "").lower(),
                    "title": tags.get("title") or tags.get("handler_name") or "",
                }
            )
            audio_idx += 1
    return streams


def pick_audio_stream_index(video_path: Path, preferred_language: str | None = None) -> int:
    """Select the best matching audio stream index (e.g., 'ja'/'jpn' in dual-audio MKVs)."""
    streams = list_audio_streams(video_path)
    if len(streams) <= 1 or not preferred_language:
        return 0

    lang_aliases = {
        "ja": {"ja", "jpn", "jap", "japanese"},
        "ko": {"ko", "kor", "korean"},
        "en": {"en", "eng", "english"},
    }
    targets = lang_aliases.get(preferred_language.lower(), {preferred_language.lower()})
    for s in streams:
        if s["language"] in targets or any(t in s["title"].lower() for t in targets):
            return s["audio_index"]
    return 0


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = 48000,
    channels: int = 2,
    audio_stream_index: int = 0,
    max_seconds: int = 0,
) -> Path:
    """Extract only the selected audio track from a video file without decoding video."""
    ffmpeg, _ = get_ffmpeg_bins()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
    ]
    if max_seconds and max_seconds > 0:
        cmd += ["-t", str(max_seconds)]
    cmd += [
        "-map",
        f"0:a:{audio_stream_index}",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    _run(cmd, "Помилка витягнення аудіодоріжки через FFmpeg")
    return output_wav


def trim_video_copy(input_video: Path, output_video: Path, max_seconds: int) -> Path:
    """Create a stream-copied preview clip of the first N seconds without re-encoding."""
    ffmpeg, _ = get_ffmpeg_bins()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_video),
        "-t",
        str(max_seconds),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c",
        "copy",
        str(output_video),
    ]
    _run(cmd, "Помилка нарізки тестового фрагмента відео")
    return output_video


def convert_to_wav(
    input_audio: Path,
    output_wav: Path,
    sample_rate: int = 48000,
    channels: int = 2,
    speed: float = 1.0,
) -> Path:
    """Convert audio clip (e.g., mp3/wav) to stereo WAV with optional pitch-preserving atempo."""
    ffmpeg, _ = get_ffmpeg_bins()
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    filters: list[str] = []
    # Chain atempo filters cleanly if outside [0.5, 2.0]
    remaining = float(speed)
    if abs(remaining - 1.0) > 0.015:
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining:.4f}")

    cmd = [ffmpeg, "-y", "-i", str(input_audio)]
    if filters:
        cmd += ["-filter:a", ",".join(filters)]
    cmd += [
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    _run(cmd, f"Помилка конвертації аудіо {input_audio.name}")
    return output_wav


def mux_dubbed_video(
    input_video: Path,
    dubbed_audio_wav: Path,
    output_video: Path,
    keep_original_track: bool = True,
    srt_uk_path: Path | None = None,
    original_audio_index: int = 0,
) -> Path:
    """Mux original video stream (stream copy, no re-encode!) with the new Ukrainian audio track."""
    ffmpeg, _ = get_ffmpeg_bins()
    output_video.parent.mkdir(parents=True, exist_ok=True)

    is_mp4 = output_video.suffix.lower() == ".mp4"

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_video),
        "-i",
        str(dubbed_audio_wav),
    ]

    has_srt = srt_uk_path is not None and srt_uk_path.exists()
    if has_srt:
        cmd += ["-i", str(srt_uk_path)]

    # Map video from input 0, dubbed audio from input 1
    cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    if keep_original_track:
        cmd += ["-map", f"0:a:{original_audio_index}?"]

    if has_srt:
        cmd += ["-map", "2:0"]

    # Copy video without re-encoding!
    cmd += ["-c:v", "copy"]

    # Encode Ukrainian track to high-quality AAC
    cmd += ["-c:a:0", "aac", "-b:a:0", "192k"]

    if keep_original_track:
        # For MP4 containers, copy audio only if codec is MP4-compatible; otherwise transcode to AAC
        if is_mp4:
            cmd += ["-c:a:1", "aac", "-b:a:1", "192k"]
        else:
            cmd += ["-c:a:1", "copy"]

    # Track metadata and defaults (set both title and handler_name for MKV & MP4 players)
    cmd += [
        "-metadata:s:a:0",
        "language=ukr",
        "-metadata:s:a:0",
        "title=Українська (AI)",
        "-metadata:s:a:0",
        "handler_name=Українська (AI)",
        "-disposition:a:0",
        "default",
    ]
    if keep_original_track:
        cmd += [
            "-metadata:s:a:1",
            "title=Оригінал",
            "-metadata:s:a:1",
            "handler_name=Оригінал",
            "-disposition:a:1",
            "0",
        ]

    if has_srt:
        sub_codec = "mov_text" if is_mp4 else "srt"
        cmd += [
            "-c:s",
            sub_codec,
            "-metadata:s:s:0",
            "language=ukr",
            "-metadata:s:s:0",
            "title=Українська",
        ]

    if is_mp4:
        cmd += ["-movflags", "+faststart"]

    cmd.append(str(output_video))
    _run(cmd, "Помилка збірки фінального відео через FFmpeg")
    return output_video
