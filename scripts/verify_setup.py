from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    print("1. Checking PyTorch + RTX GPU...")
    import torch

    assert torch.cuda.is_available(), "CUDA is not available in PyTorch!"
    device_name = torch.cuda.get_device_name(0)
    x = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    y = x @ x
    torch.cuda.synchronize()
    print(f"   OK: {device_name}, CUDA {torch.version.cuda}, matmul sum={float(y.sum()):.2f}")

    print("2. Checking FFmpeg / FFprobe...")
    from src.audio.ffmpeg import extract_audio_wav, get_ffmpeg_bins, mux_dubbed_video, probe_media

    ffmpeg, ffprobe = get_ffmpeg_bins()
    print(f"   OK: ffmpeg={ffmpeg}")
    print(f"   OK: ffprobe={ffprobe}")

    print("3. Checking faster-whisper on CUDA...")
    from src.asr import register_windows_cuda_dlls
    from faster_whisper import WhisperModel

    register_windows_cuda_dlls()
    wmodel = WhisperModel("tiny", device="cuda", compute_type="float16")
    del wmodel
    print("   OK: faster-whisper CUDA float16 initialized cleanly!")

    print("4. Checking Edge TTS + Audio Mixing + Video Muxing end-to-end...")
    from src.audio.mixer import build_mixed_audio
    from src.models import Segment
    from src.translators import write_srt
    from src.tts import synthesize_segments

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample_vid = tmp_dir / "sample.mp4"
        # Generate a 4-second synthetic test video with a 440Hz tone
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=320x240:d=4",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=4",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(sample_vid),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        bg_wav = extract_audio_wav(sample_vid, tmp_dir / "bg.wav", sample_rate=48000, channels=2)
        segs = [
            Segment(id=1, start=0.3, end=2.0, text="Hello world", translated_text="Привіт, світе!", gender="male"),
            Segment(id=2, start=2.2, end=3.8, text="It works!", translated_text="Усе працює чудово!", gender="female"),
        ]
        synthesize_segments(segs, voice_mode="edge_auto", work_dir=tmp_dir / "tts", log=print)
        mixed_wav = build_mixed_audio(
            background_wav=bg_wav,
            segments=segs,
            output_wav=tmp_dir / "mixed.wav",
            work_dir=tmp_dir / "mix",
            dubbing_mode="voiceover",
            log=print,
        )
        srt_path = write_srt(segs, tmp_dir / "uk.srt", translated=True)
        out_mp4 = mux_dubbed_video(
            input_video=sample_vid,
            dubbed_audio_wav=mixed_wav,
            output_video=tmp_dir / "out_uk.mp4",
            keep_original_track=True,
            srt_uk_path=srt_path,
        )
        info = probe_media(out_mp4)
        streams = [s.get("codec_type") for s in info.get("streams", [])]
        print(f"   OK: Output MP4 streams = {streams}")
        assert streams.count("video") == 1, f"Expected 1 video stream, got {streams}"
        assert streams.count("audio") == 2, f"Expected 2 audio streams, got {streams}"

    print("5. Checking Demucs + google-genai + Gradio imports & UI build...")
    import demucs.pretrained  # noqa: F401
    from google import genai  # noqa: F401
    from app import build_ui

    demo = build_ui()
    assert demo is not None
    print("   OK: Demucs, google-genai, and Gradio UI built cleanly!")
    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
