from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asr import transcribe_audio
from src.audio.ffmpeg import (
    convert_to_wav,
    extract_audio_wav,
    get_ffmpeg_bins,
    get_media_duration,
    has_audio_stream,
    mux_dubbed_video,
    probe_media,
)
from src.audio.mixer import build_mixed_audio
from src.audio.separator import separate_background_audio
from src.models import Segment
from src.translators import write_srt
from src.tts import synthesize_segments


async def _make_tts_clip(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice)
    await comm.save(str(out_mp3))


def _make_music_bed(duration_sec: float, sr: int = 48000) -> np.ndarray:
    """Create a pleasant gentle stereo chord bed so Demucs has real music to preserve."""
    n = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    # Soft C-major / A-minor pad chord (220Hz, 261.6Hz, 329.6Hz, 440Hz)
    left = (
        0.04 * np.sin(2 * np.pi * 220.0 * t)
        + 0.03 * np.sin(2 * np.pi * 261.63 * t)
        + 0.025 * np.sin(2 * np.pi * 329.63 * t)
    )
    right = (
        0.04 * np.sin(2 * np.pi * 220.0 * t + 0.3)
        + 0.03 * np.sin(2 * np.pi * 329.63 * t)
        + 0.025 * np.sin(2 * np.pi * 440.0 * t)
    )
    return np.stack([left, right], axis=1).astype(np.float32)


def _create_test_video(
    tmp_dir: Path,
    filename: str,
    speech_lines: list[tuple[float, str, str]],
    duration_sec: float,
    channels: int = 2,
    audio_codec: str = "aac",
) -> Path:
    ffmpeg, _ = get_ffmpeg_bins()
    sr = 48000
    bed = _make_music_bed(duration_sec, sr)

    for idx, (start_sec, text, voice) in enumerate(speech_lines):
        mp3 = tmp_dir / f"src_{filename}_{idx}.mp3"
        wav = tmp_dir / f"src_{filename}_{idx}.wav"
        asyncio.run(_make_tts_clip(text, voice, mp3))
        convert_to_wav(mp3, wav, sample_rate=sr, channels=2)
        clip, _ = sf.read(str(wav), dtype="float32", always_2d=True)
        s = int(start_sec * sr)
        e = min(bed.shape[0], s + clip.shape[0])
        if e > s:
            bed[s:e] += clip[: e - s] * 0.8

    bed = np.clip(bed, -0.95, 0.95)
    mix_wav = tmp_dir / f"src_{filename}_mix.wav"
    if channels == 6:
        # Simulate 5.1 surround audio track (FL, FR, FC, LFE, BL, BR)
        mono = bed.mean(axis=1, keepdims=True)
        surround = np.hstack([bed[:, 0:1] * 0.5, bed[:, 1:2] * 0.5, mono * 0.8, mono * 0.1, bed * 0.3])
        sf.write(str(mix_wav), surround.astype(np.float32), sr, subtype="PCM_16")
    else:
        sf.write(str(mix_wav), bed, sr, subtype="PCM_16")

    out_video = tmp_dir / filename
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=30:duration={duration_sec}",
        "-i",
        str(mix_wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        audio_codec,
        "-shortest",
        str(out_video),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_video


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ffmpeg, _ = get_ffmpeg_bins()

        print("=== TEST 1: Audio extraction (MP4 stereo, MKV 5.1 surround + Cyrillic filename, silent video) ===")
        # 1a. Video with Japanese dialogue + music (MP4)
        ja_video = _create_test_video(
            tmp_dir,
            "тест_японська_аніме.mp4",
            [
                (0.5, "おはようございます。今日はいい天気ですね。", "ja-JP-NanamiNeural"),
                (4.2, "はい、本当に素晴らしい一日になりそうです。", "ja-JP-KeitaNeural"),
            ],
            duration_sec=8.5,
            channels=2,
            audio_codec="aac",
        )
        assert has_audio_stream(ja_video), "JA MP4 must have audio"
        ja_dur = get_media_duration(ja_video)
        ja_16k = extract_audio_wav(ja_video, tmp_dir / "ja_16k.wav", sample_rate=16000, channels=1)
        ja_48k = extract_audio_wav(ja_video, tmp_dir / "ja_48k.wav", sample_rate=48000, channels=2)
        d16, sr16 = sf.read(str(ja_16k), always_2d=True)
        d48, sr48 = sf.read(str(ja_48k), always_2d=True)
        dur16 = d16.shape[0] / sr16
        dur48 = d48.shape[0] / sr48
        print(f"  MP4 (Cyrillic): video={ja_dur:.3f}s | 16k_mono={dur16:.3f}s ({sr16}Hz, {d16.shape[1]}ch) | 48k_stereo={dur48:.3f}s ({sr48}Hz, {d48.shape[1]}ch)")
        assert sr16 == 16000 and d16.shape[1] == 1
        assert sr48 == 48000 and d48.shape[1] == 2
        assert abs(ja_dur - dur48) < 0.15, f"Duration drift too large: {ja_dur} vs {dur48}"

        # 1b. MKV with 5.1 surround audio (Korean speech) -> verifies clean downmix to stereo & mono
        ko_video = _create_test_video(
            tmp_dir,
            "тест_корейська_5_1.mkv",
            [
                (0.6, "안녕하세요. 만나서 반갑습니다.", "ko-KR-SunHiNeural"),
            ],
            duration_sec=5.0,
            channels=6,
            audio_codec="ac3",
        )
        ko_probe = probe_media(ko_video)
        ko_audio_stream = [s for s in ko_probe["streams"] if s["codec_type"] == "audio"][0]
        ko_16k = extract_audio_wav(ko_video, tmp_dir / "ko_16k.wav", sample_rate=16000, channels=1)
        ko_48k = extract_audio_wav(ko_video, tmp_dir / "ko_48k.wav", sample_rate=48000, channels=2)
        kd48, ksr48 = sf.read(str(ko_48k), always_2d=True)
        print(f"  MKV (5.1 AC3 -> stereo): input_ch={ko_audio_stream['channels']} ({ko_audio_stream['codec_name']}) -> extracted={ksr48}Hz, {kd48.shape[1]}ch, rms={float(np.sqrt(np.mean(kd48**2))):.4f}")
        assert ko_audio_stream["channels"] == 6
        assert kd48.shape[1] == 2 and float(np.sqrt(np.mean(kd48**2))) > 0.01

        # 1c. Video with NO audio stream -> verifies has_audio_stream returns False
        silent_vid = tmp_dir / "no_audio.mp4"
        subprocess.run(
            [ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=black:s=160x120:d=1", "-c:v", "libx264", str(silent_vid)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert not has_audio_stream(silent_vid), "Silent video should report has_audio_stream=False"
        print("  Silent video detection: OK (has_audio_stream=False)")

        print("\n=== TEST 2: GPU Whisper transcription (Japanese + Korean) on RTX 5070 ===")
        t0 = time.perf_counter()
        ja_segs, ja_lang = transcribe_audio(ja_16k, model_name="base", source_language="ja", log=lambda m: print(" ", m))
        print(f"  JA ({time.perf_counter() - t0:.2f}s): {[(round(s.start,2), round(s.end,2), s.text) for s in ja_segs]}")
        assert len(ja_segs) >= 1, "Failed to transcribe Japanese"

        t0 = time.perf_counter()
        ko_segs, ko_lang = transcribe_audio(ko_16k, model_name="base", source_language="ko", log=lambda m: print(" ", m))
        print(f"  KO ({time.perf_counter() - t0:.2f}s): {[(round(s.start,2), round(s.end,2), s.text) for s in ko_segs]}")
        assert len(ko_segs) >= 1, "Failed to transcribe Korean"

        print("\n=== TEST 3: GPU Demucs (htdemucs) vocal separation on RTX 5070 ===")
        t0 = time.perf_counter()
        no_vocals = separate_background_audio(
            ja_48k,
            tmp_dir / "ja_no_vocals.wav",
            log=lambda m: print(" ", m),
        )
        dt_demucs = time.perf_counter() - t0
        orig_audio, orig_sr = sf.read(str(ja_48k), dtype="float32", always_2d=True)
        bg_audio, bg_sr = sf.read(str(no_vocals), dtype="float32", always_2d=True)
        orig_rms = float(np.sqrt(np.mean(orig_audio**2)))
        bg_rms = float(np.sqrt(np.mean(bg_audio**2)))
        print(
            f"  Demucs finished in {dt_demucs:.2f}s | orig_samples={orig_audio.shape[0]} vs bg_samples={bg_audio.shape[0]} | "
            f"orig_rms={orig_rms:.4f} -> no_vocals_rms={bg_rms:.4f}"
        )
        assert orig_audio.shape == bg_audio.shape, "Demucs output shape must match input exactly!"
        assert orig_sr == bg_sr == 48000
        assert bg_rms < orig_rms * 0.75, "Demucs should noticeably reduce vocal energy!"
        assert bg_rms > 0.005, "Demucs should preserve the background music bed!"

        print("\n=== TEST 4: Ukrainian TTS + timing fit (incl. speedup) + voiceover & Demucs mixing + MP4/MKV muxing ===")
        # Intentionally include a longer Ukrainian line to exercise atempo speedup & ducking!
        test_segs = [
            Segment(
                id=1,
                start=0.5,
                end=2.8,
                text="おはようございます。今日はいい天気ですね。",
                translated_text="Доброго ранку! Сьогодні справді надзвичайно чудова й сонячна погода надворі!",
                gender="female",
            ),
            Segment(
                id=2,
                start=4.2,
                end=7.5,
                text="はい、本当に素晴らしい一日になりそうです。",
                translated_text="Так, схоже, сьогодні буде справді прекрасний день.",
                gender="male",
            ),
        ]
        synthesize_segments(test_segs, voice_mode="edge_auto", work_dir=tmp_dir / "tts", log=lambda m: print(" ", m))

        # 4a. Voice-over mix + MP4 muxing
        vo_wav = build_mixed_audio(
            background_wav=ja_48k,
            segments=test_segs,
            output_wav=tmp_dir / "vo_mixed.wav",
            work_dir=tmp_dir / "mix_vo",
            dubbing_mode="voiceover",
            ducking_volume=0.18,
            max_speedup=1.28,
            log=lambda m: print(" ", m),
        )
        vo_data, _ = sf.read(str(vo_wav), dtype="float32", always_2d=True)
        vo_peak = float(np.max(np.abs(vo_data)))
        print(f"  Voiceover mixed WAV: samples={vo_data.shape[0]} (exact match={vo_data.shape[0] == orig_audio.shape[0]}), peak={vo_peak:.4f}")
        assert vo_data.shape == orig_audio.shape
        assert vo_peak <= 0.97, f"Clipping detected: peak={vo_peak}"

        srt_uk = write_srt(test_segs, tmp_dir / "ja_uk.srt", translated=True)
        out_mp4 = mux_dubbed_video(
            input_video=ja_video,
            dubbed_audio_wav=vo_wav,
            output_video=tmp_dir / "out_voiceover.mp4",
            keep_original_track=True,
            srt_uk_path=srt_uk,
        )

        # 4b. Demucs dub mix + MKV muxing
        dub_wav = build_mixed_audio(
            background_wav=no_vocals,
            segments=test_segs,
            output_wav=tmp_dir / "dub_mixed.wav",
            work_dir=tmp_dir / "mix_dub",
            dubbing_mode="demucs",
            max_speedup=1.28,
            log=lambda m: print(" ", m),
        )
        out_mkv = mux_dubbed_video(
            input_video=ja_video,
            dubbed_audio_wav=dub_wav,
            output_video=tmp_dir / "out_demucs.mkv",
            keep_original_track=True,
            srt_uk_path=srt_uk,
        )

        orig_v_stream = [s for s in probe_media(ja_video)["streams"] if s["codec_type"] == "video"][0]
        for label, path in [("MP4 Voiceover", out_mp4), ("MKV Demucs", out_mkv)]:
            info = probe_media(path)
            v_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
            a_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
            s_streams = [s for s in info["streams"] if s["codec_type"] == "subtitle"]
            out_dur = float(info["format"]["duration"])
            print(
                f"  {label}: duration={out_dur:.3f}s (orig={ja_dur:.3f}s) | "
                f"video={v_streams[0]['codec_name']} {v_streams[0]['width']}x{v_streams[0]['height']} "
                f"(frames={v_streams[0].get('nb_frames')}, orig={orig_v_stream.get('nb_frames')}) | "
                f"audio={[ (a.get('codec_name'), a.get('tags', {}).get('language'), a.get('tags', {}).get('title'), a.get('disposition', {}).get('default')) for a in a_streams ]} | "
                f"subs={len(s_streams)}"
            )
            assert len(v_streams) == 1
            assert v_streams[0]["codec_name"] == orig_v_stream["codec_name"]
            assert len(a_streams) == 2
            assert a_streams[0]["tags"].get("language") == "ukr"
            assert a_streams[0]["disposition"].get("default") == 1
            assert a_streams[1]["disposition"].get("default") == 0
            assert len(s_streams) == 1
            assert abs(out_dur - ja_dur) < 0.15

        print("\nALL AUDIO EXTRACTION, GPU WHISPER, GPU DEMUCS, MIXING & MUXING TESTS PASSED!")


if __name__ == "__main__":
    main()
