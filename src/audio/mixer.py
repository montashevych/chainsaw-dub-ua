from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from src.audio.ffmpeg import convert_to_wav
from src.models import Segment


SAMPLE_RATE = 48000


def _trim_silence(audio: np.ndarray, threshold: float = 0.0025, pad_samples: int = 2400) -> np.ndarray:
    """Trim leading and trailing silence from a stereo float32 audio clip."""
    if audio.size == 0:
        return audio
    mono_abs = np.max(np.abs(audio), axis=1)
    active = np.flatnonzero(mono_abs > threshold)
    if active.size == 0:
        return audio
    start = max(0, int(active[0]) - pad_samples)
    end = min(audio.shape[0], int(active[-1]) + pad_samples)
    return audio[start:end]


def _apply_edge_fades(audio: np.ndarray, fade_samples: int = 480) -> np.ndarray:
    """Apply short linear fade-in/fade-out (10 ms at 48 kHz) to prevent clicks."""
    n = audio.shape[0]
    fade = min(fade_samples, n // 4)
    if fade <= 1:
        return audio
    out = audio.copy()
    ramp_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    ramp_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    out[:fade] *= ramp_in
    out[-fade:] *= ramp_out
    return out


def _apply_ducking_region(
    envelope: np.ndarray,
    start_idx: int,
    end_idx: int,
    duck_level: float,
    attack_samples: int = 7200,   # 150 ms
    release_samples: int = 9600,  # 200 ms
) -> None:
    """Smoothly dip background volume envelope around a speech clip."""
    total = envelope.shape[0]
    s = max(0, start_idx)
    e = min(total, end_idx)
    if e <= s:
        return

    # Core region at duck_level
    envelope[s:e] = np.minimum(envelope[s:e], duck_level)

    # Smooth attack ramp before speech starts
    att_start = max(0, s - attack_samples)
    att_len = s - att_start
    if att_len > 1:
        ramp = np.linspace(1.0, duck_level, att_len, dtype=np.float32)
        envelope[att_start:s] = np.minimum(envelope[att_start:s], ramp)

    # Smooth release ramp after speech ends
    rel_end = min(total, e + release_samples)
    rel_len = rel_end - e
    if rel_len > 1:
        ramp = np.linspace(duck_level, 1.0, rel_len, dtype=np.float32)
        envelope[e:rel_end] = np.minimum(envelope[e:rel_end], ramp)


def _normalize_rms(clip: np.ndarray, target_rms: float = 0.14, max_gain: float = 2.5) -> np.ndarray:
    """Match voice loudness across clips so every line sounds evenly balanced."""
    rms = float(np.sqrt(np.mean(clip ** 2)))
    if rms < 1e-5:
        return clip
    gain = min(max_gain, target_rms / rms)
    return clip * gain


def build_mixed_audio(
    background_wav: Path,
    segments: list[Segment],
    output_wav: Path,
    work_dir: Path,
    dubbing_mode: str = "voiceover",
    ducking_volume: float = 0.18,
    voice_gain: float = 1.05,
    max_speedup: float = 1.28,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> Path:
    """Time-align Ukrainian TTS clips and mix them cleanly with background audio."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    emit("Синхронізація таймінгів і зведення аудіодоріжки...")
    bg, sr = sf.read(str(background_wav), dtype="float32", always_2d=True)
    if bg.shape[1] == 1:
        bg = np.repeat(bg, 2, axis=1)
    elif bg.shape[1] > 2:
        bg = bg[:, :2]

    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly

        bg = resample_poly(bg, SAMPLE_RATE, sr, axis=0).astype(np.float32)
        sr = SAMPLE_RATE

    total_samples = bg.shape[0]
    voice_track = np.zeros((total_samples, 2), dtype=np.float32)
    duck_envelope = np.ones((total_samples,), dtype=np.float32)

    # Respect user's background volume slider in both voiceover and Demucs modes
    effective_duck = max(0.0, min(1.0, float(ducking_volume)))

    converted_dir = work_dir / "aligned"
    converted_dir.mkdir(parents=True, exist_ok=True)

    cursor_sample = 0
    gap_samples = int(0.03 * sr)
    total_segs = len(segments)
    sped_up_count = 0

    for idx, seg in enumerate(segments):
        if seg.audio_path is None or not seg.audio_path.exists():
            continue

        raw_wav = converted_dir / f"raw_{seg.id:05d}.wav"
        convert_to_wav(seg.audio_path, raw_wav, sample_rate=sr, channels=2, speed=1.0)
        clip, _ = sf.read(str(raw_wav), dtype="float32", always_2d=True)
        clip = _trim_silence(clip)
        if clip.shape[0] < 100:
            continue

        clip_dur = clip.shape[0] / sr

        # Determine how much time slot is available before the next segment
        if idx + 1 < total_segs:
            next_start = segments[idx + 1].start
            available = max(seg.duration, next_start - seg.start - 0.04)
        else:
            remaining_video = max(seg.duration, (total_samples / sr) - seg.start)
            available = min(remaining_video, seg.duration + 1.5)

        # Speed up smoothly only if clip overflows available slot
        if clip_dur > available and available > 0.25 and max_speedup > 1.01:
            needed_speed = min(max_speedup, clip_dur / available)
            if needed_speed > 1.03:
                fast_wav = converted_dir / f"fast_{seg.id:05d}.wav"
                convert_to_wav(raw_wav, fast_wav, sample_rate=sr, channels=2, speed=needed_speed)
                clip, _ = sf.read(str(fast_wav), dtype="float32", always_2d=True)
                clip = _trim_silence(clip)
                sped_up_count += 1

        clip = _normalize_rms(clip) * float(voice_gain)
        clip = _apply_edge_fades(clip)

        desired_start = int(seg.start * sr)
        start_sample = max(desired_start, cursor_sample + gap_samples) if cursor_sample > 0 else desired_start
        if start_sample >= total_samples:
            break

        end_sample = min(total_samples, start_sample + clip.shape[0])
        usable_len = end_sample - start_sample
        if usable_len <= 0:
            continue

        voice_track[start_sample:end_sample] += clip[:usable_len]
        _apply_ducking_region(
            envelope=duck_envelope,
            start_idx=start_sample,
            end_idx=end_sample,
            duck_level=effective_duck,
        )
        cursor_sample = end_sample

        if progress_cb and total_segs > 0:
            progress_cb((idx + 1) / total_segs)

    # Mix in-place to cut peak RAM usage in half for 2+ hour movies
    bg *= duck_envelope[:, None]
    del duck_envelope
    bg += voice_track
    del voice_track

    # Soft peak limiter to prevent digital clipping while keeping speech punchy
    peak = float(np.max(np.abs(bg)))
    if peak > 0.96:
        scale = 0.95 / max(0.95, peak * 0.85)
        np.multiply(bg, scale, out=bg)
        np.tanh(bg, out=bg)
        np.multiply(bg, 0.96, out=bg)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), bg, sr, subtype="PCM_16")
    del bg
    emit(
        f"Аудіо зведено (прискорено {sped_up_count}/{total_segs} реплік "
        f"до {max_speedup:.2f}x для збереження таймінгу)."
    )
    return output_wav
