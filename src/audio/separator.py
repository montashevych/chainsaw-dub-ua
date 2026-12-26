from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.config import clear_cuda_cache


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    if audio.shape[1] > 2:
        return audio[:, :2]
    return audio


def separate_background_audio(
    input_wav: Path,
    output_no_vocals_wav: Path,
    model_name: str = "htdemucs",
    output_vocals_wav: Path | None = None,
    chunk_sec: float = 300.0,
    pad_sec: float = 2.0,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Remove original vocals using Demucs on GPU in streaming chunks (low VRAM for 2h+ movies)."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    def emit(msg: str) -> None:
        if log:
            log(msg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emit(f"Завантаження Demucs ({model_name}) на {device.upper()} для видалення оригінального голосу...")

    model = get_model(model_name)
    model.to(device)
    model.eval()
    target_sr = int(model.samplerate)
    stem_names = list(model.sources)

    try:
        output_no_vocals_wav.parent.mkdir(parents=True, exist_ok=True)
        if output_vocals_wav is not None:
            output_vocals_wav.parent.mkdir(parents=True, exist_ok=True)

        with sf.SoundFile(str(input_wav), "r") as src_file:
            orig_sr = int(src_file.samplerate)
            orig_len = len(src_file)
            chunk_frames = max(orig_sr, int(round(chunk_sec * orig_sr)))
            pad_frames = max(0, int(round(pad_sec * orig_sr)))
            num_chunks = max(1, (orig_len + chunk_frames - 1) // chunk_frames)

            emit(
                f"Розділення аудіодоріжки (голос / фон + музика, "
                f"потоково: {num_chunks} част. по {int(chunk_sec)} с)..."
            )

            voc_ctx = (
                sf.SoundFile(str(output_vocals_wav), "w", samplerate=orig_sr, channels=2, subtype="PCM_16")
                if output_vocals_wav is not None
                else None
            )
            try:
                with sf.SoundFile(
                    str(output_no_vocals_wav), "w", samplerate=orig_sr, channels=2, subtype="PCM_16"
                ) as bg_file:
                    for idx in range(num_chunks):
                        core_start = idx * chunk_frames
                        core_end = min(orig_len, core_start + chunk_frames)
                        core_len = core_end - core_start

                        read_start = max(0, core_start - pad_frames)
                        read_end = min(orig_len, core_end + pad_frames)
                        pad_left = core_start - read_start
                        expected_read_len = read_end - read_start

                        src_file.seek(read_start)
                        chunk_audio = _ensure_stereo(src_file.read(expected_read_len, dtype="float32", always_2d=True))

                        if orig_sr != target_sr:
                            audio_model = resample_poly(chunk_audio, target_sr, orig_sr, axis=0).astype(np.float32)
                        else:
                            audio_model = chunk_audio

                        # Shape: (batch=1, channels=2, samples)
                        wav_tensor = torch.from_numpy(audio_model.T).unsqueeze(0).to(device)
                        ref = wav_tensor.mean(dim=1)
                        mean = ref.mean()
                        std = ref.std() + 1e-8
                        wav_norm = (wav_tensor - mean) / std

                        with torch.no_grad():
                            sources = apply_model(
                                model,
                                wav_norm,
                                device=device,
                                shifts=1,
                                split=True,
                                overlap=0.25,
                                progress=False,
                            )

                        sources = sources * std + mean
                        no_vocals_tensor = torch.zeros_like(sources[0, 0])
                        vocals_tensor = None
                        for s_idx, name in enumerate(stem_names):
                            if name == "vocals":
                                vocals_tensor = sources[0, s_idx]
                            else:
                                no_vocals_tensor += sources[0, s_idx]

                        def _finalize_chunk(tensor) -> np.ndarray:
                            arr = tensor.cpu().numpy().T.astype(np.float32)
                            if target_sr != orig_sr:
                                arr = resample_poly(arr, orig_sr, target_sr, axis=0).astype(np.float32)
                            # Slice out exact core [pad_left : pad_left + core_len]
                            arr = arr[pad_left : pad_left + core_len]
                            if arr.shape[0] > core_len:
                                arr = arr[:core_len]
                            elif arr.shape[0] < core_len:
                                pad = np.zeros((core_len - arr.shape[0], 2), dtype=np.float32)
                                arr = np.vstack([arr, pad])
                            return arr

                        bg_file.write(_finalize_chunk(no_vocals_tensor))
                        if voc_ctx is not None and vocals_tensor is not None:
                            voc_ctx.write(_finalize_chunk(vocals_tensor))

                        del wav_tensor, wav_norm, sources, no_vocals_tensor, vocals_tensor
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        if num_chunks > 1:
                            emit(
                                f"Demucs: оброблено частину {idx + 1}/{num_chunks} "
                                f"({int(core_end / orig_sr)}/{int(orig_len / orig_sr)} с)..."
                            )
            finally:
                if voc_ctx is not None:
                    voc_ctx.close()

        emit("Оригінальний голос відділено, фон і музика збережені.")
        return output_no_vocals_wav
    finally:
        del model
        clear_cuda_cache()
