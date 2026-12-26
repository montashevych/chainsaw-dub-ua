from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from src.config import clear_cuda_cache as _clear_cuda
from src.models import Segment
from src.tts.holos import _prepare_holos_ipa, _synthesize_holos_text


FISH_STUDIO_REF_TEXT = (
    "Доброго дня! Сьогодні чудовий день, щоб спокійно поговорити "
    "й усе детально обговорити. Сподіваюся, у вас усе добре."
)


def _ensure_uk_studio_refs(
    voice_names: list[str],
    device: str,
    log: Callable[[str], None] | None = None,
) -> dict[str, tuple[Path, str]]:
    """Generate & cache clean Ukrainian studio reference WAVs via HolosTTS for Fish Speech 4-voice cast."""
    hf_home = Path(
        os.environ.get(
            "HF_HOME",
            str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"),
        )
    )
    refs_dir = hf_home / "fish_studio_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    unique_voices = list(dict.fromkeys(voice_names))
    safe_map = {v: re.sub(r"[^\w\-]+", "_", v, flags=re.UNICODE).strip("_") or "voice" for v in unique_voices}
    missing = [v for v in unique_voices if not (refs_dir / f"{safe_map[v]}.wav").exists()]

    if missing:
        if log:
            log(f"Підготовка чистих українських еталонів для Fish Speech ({len(missing)} голосів)...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from holos.models import HolosTTS
            from ipa_uk import ipa
            from ukrainian_word_stress import StressSymbol, Stressifier

        holos_model = HolosTTS("patriotyk/HolosTTS", device=device)
        stressify = Stressifier()
        available = list(holos_model.voices.keys())
        try:
            for v in missing:
                chosen = v if v in available else available[0]
                wav = _synthesize_holos_text(
                    model=holos_model,
                    voice=chosen,
                    text=FISH_STUDIO_REF_TEXT,
                    stressify=stressify,
                    stress_accent=StressSymbol.CombiningAcuteAccent,
                    ipa_fn=ipa,
                    speed=1.0,
                )
                if wav is not None and wav.size > 100:
                    out_wav = refs_dir / f"{safe_map[v]}.wav"
                    sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
        finally:
            del holos_model
            _clear_cuda()

    return {
        v: (refs_dir / f"{safe_map[v]}.wav", FISH_STUDIO_REF_TEXT)
        for v in unique_voices
        if (refs_dir / f"{safe_map[v]}.wav").exists()
    }


def _ensure_fish_uk_checkpoint(log: Callable[[str], None] | None = None) -> Path:
    """Download skypro1111/fish-speech-1.5-ukrainian weights to local .cache on first use."""
    hf_home = Path(
        os.environ.get(
            "HF_HOME",
            str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"),
        )
    )
    ckpt_dir = hf_home / "fish-speech-1.5-ukrainian"
    model_pth = ckpt_dir / "model.pth"
    decoder_pth = ckpt_dir / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"

    if model_pth.exists() and decoder_pth.exists():
        return ckpt_dir

    if log:
        log("Завантаження ваг Fish Speech 1.5 UA у локальний кеш (один раз)...")
    from huggingface_hub import snapshot_download

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="skypro1111/fish-speech-1.5-ukrainian",
        local_dir=str(ckpt_dir),
    )
    return ckpt_dir


def _build_gender_reference_wavs(
    segments: list[Segment],
    actor_source_wav: Path,
    work_dir: Path,
    clone_skip_seconds: float = 15.0,
    max_ref_sec: float = 12.0,
) -> dict[str, tuple[Path, str]]:
    """Create up to 2 clean reference WAVs (male/female) paired with their transcript text."""
    skip_s = max(0.0, float(clone_skip_seconds or 0.0))
    clips_dir = work_dir / "_fish_refs"
    clips_dir.mkdir(parents=True, exist_ok=True)

    by_gender: dict[str, list[Segment]] = {"male": [], "female": []}
    for seg in segments:
        g = "female" if seg.gender == "female" else "male"
        by_gender[g].append(seg)

    refs: dict[str, tuple[Path, str]] = {}
    with sf.SoundFile(str(actor_source_wav)) as af:
        sample_rate = int(af.samplerate)
        total_samples = len(af)
        gap_frames = int(0.05 * sample_rate)
        max_ref_frames = int(max_ref_sec * sample_rate)

        for g in ("male", "female"):
            all_g = by_gender[g]
            preferred = [s for s in all_g if s.start >= skip_s and s.duration >= 1.2]
            if not preferred:
                preferred = [s for s in all_g if s.start >= skip_s and s.duration >= 0.65]
            if not preferred:
                preferred = [s for s in all_g if s.duration >= 0.65]
            candidates = sorted(preferred, key=lambda s: s.duration, reverse=True)
            if not candidates:
                continue

            ref_parts: list[np.ndarray] = []
            ref_texts: list[str] = []
            accum = 0
            for seg in candidates:
                s_idx = max(0, int(seg.start * sample_rate))
                e_idx = min(total_samples, int(seg.end * sample_rate))
                n_frames = e_idx - s_idx
                if n_frames <= 0:
                    continue
                af.seek(s_idx)
                clip = af.read(n_frames, dtype="float32", always_2d=True)
                peak = float(np.max(np.abs(clip)))
                if peak < 0.005:
                    continue
                clip_norm = (clip / peak) * 0.85
                if ref_parts:
                    ref_parts.append(np.zeros((gap_frames, clip_norm.shape[1]), dtype=np.float32))
                    accum += gap_frames
                take = min(clip_norm.shape[0], max_ref_frames - accum)
                if take <= 0:
                    break
                ref_parts.append(clip_norm[:take])
                if seg.text.strip():
                    ref_texts.append(seg.text.strip())
                accum += take
                if accum >= max_ref_frames:
                    break

            if ref_parts:
                combined = np.concatenate(ref_parts, axis=0)
                ref_path = clips_dir / f"fish_gender_{g}_ref.wav"
                sf.write(str(ref_path), combined.astype(np.float32), sample_rate, subtype="PCM_16")
                refs[g] = (ref_path, " ".join(ref_texts).strip())

    return refs


def _synthesize_fish_all(
    segments: list[Segment],
    voice_mode: str,
    work_dir: Path,
    male_voice: str = "Speaker_42",
    male2_voice: str = "Speaker_18",
    female_voice: str = "Speaker_43",
    female2_voice: str = "Speaker_30",
    clone_audio_path: str | None = None,
    actor_source_wav: Path | None = None,
    clone_skip_seconds: float = 15.0,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> None:
    import torch

    def emit(msg: str) -> None:
        if log:
            log(msg)

    if voice_mode == "fish_clone" and (not clone_audio_path or not Path(clone_audio_path).exists()):
        raise ValueError(
            "Для режиму «Fish Speech — Клонування» завантажте аудіозразок (5–15 с чистого мовлення)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    cast_refs: dict[str, tuple[Path, str]] = {}
    if voice_mode == "fish_cast":
        studio_refs = _ensure_uk_studio_refs(
            [male_voice, male2_voice, female_voice, female2_voice],
            device=device,
            log=emit,
        )
        role_voice_names = {
            "male_1": male_voice,
            "male_2": male2_voice,
            "female_1": female_voice,
            "female_2": female2_voice,
        }
        for r, vname in role_voice_names.items():
            if vname in studio_refs:
                cast_refs[r] = studio_refs[vname]
        emit(
            f"Fish Speech 4 голоси: чол1={male_voice}, чол2={male2_voice}, "
            f"жін1={female_voice}, жін2={female2_voice}"
        )

    ckpt_dir = _ensure_fish_uk_checkpoint(log=emit)
    decoder_pth = ckpt_dir / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"

    gender_refs: dict[str, tuple[Path, str]] = {}
    if voice_mode == "fish_auto_clone" and actor_source_wav and actor_source_wav.exists():
        emit(
            f"Підготовка 2 референсних голосів для Fish Speech "
            f"(пропускаємо перші {int(max(0.0, clone_skip_seconds))} с)..."
        )
        gender_refs = _build_gender_reference_wavs(
            segments=segments,
            actor_source_wav=actor_source_wav,
            work_dir=work_dir,
            clone_skip_seconds=clone_skip_seconds,
        )

    emit(f"Завантаження Fish Speech 1.5 UA на {device.upper()}...")
    import torchaudio

    # Compatibility shim for torchaudio 2.11+ where list_audio_backends / backend arg were removed
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
        _orig_ta_load = torchaudio.load

        def _sf_ta_load(uri, *args, **kwargs):
            data, orig_sr = sf.read(uri, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), int(orig_sr)

        torchaudio.load = _sf_ta_load  # type: ignore[assignment]

    from fish_speech_lib import FishSpeech

    try:
        with FishSpeech(
            device=device,
            half=(device == "cuda"),
            compile_model=False,
            llama_checkpoint_path=str(ckpt_dir),
            decoder_checkpoint_path=str(decoder_pth),
        ) as tts:
            total = len(segments)
            emit(f"Емоційне озвучення {total} реплік через Fish Speech 1.5 UA ({device.upper()})...")

            for idx, seg in enumerate(segments, start=1):
                text = seg.translated_text.strip()
                if not text:
                    seg.audio_path = None
                    continue

                ref_audio: str | None = None
                ref_text = ""
                if voice_mode == "fish_cast" and cast_refs:
                    fallback_key = "female_1" if seg.gender == "female" else "male_1"
                    chosen = cast_refs.get(seg.role) or cast_refs.get(fallback_key) or next(iter(cast_refs.values()))
                    ref_audio = str(chosen[0])
                    ref_text = chosen[1]
                elif voice_mode == "fish_auto_clone" and gender_refs:
                    g = "female" if seg.gender == "female" else "male"
                    other = "male" if g == "female" else "female"
                    chosen = gender_refs.get(g) or gender_refs.get(other)
                    if chosen is not None:
                        ref_audio = str(chosen[0])
                        ref_text = chosen[1]
                elif voice_mode == "fish_clone" and clone_audio_path:
                    ref_audio = str(clone_audio_path)

                sr, wav = tts(
                    text=text,
                    reference_audio=ref_audio,
                    reference_audio_text=ref_text,
                    max_new_tokens=600,
                    use_memory_cache=True,
                )
                data = np.asarray(wav, dtype=np.float32).squeeze()
                if data.ndim > 1:
                    data = data.mean(axis=1)
                if data.size > 100:
                    peak = float(np.max(np.abs(data)))
                    if peak > 1e-5:
                        data = (data / peak) * 0.92
                    # Gentle 8 ms fade-in/out + 15 ms leading silence
                    fade = min(int(0.008 * sr), data.shape[0] // 4)
                    if fade > 1:
                        data = data.copy()
                        data[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        data[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    lead_pad = np.zeros(int(0.015 * sr), dtype=np.float32)
                    data = np.concatenate([lead_pad, data])

                    out_wav = work_dir / f"seg_{seg.id:05d}.wav"
                    sf.write(str(out_wav), data, int(sr), subtype="PCM_16")
                    seg.audio_path = out_wav
                else:
                    seg.audio_path = None

                if progress_cb and total > 0:
                    progress_cb(idx / total)
    finally:
        _clear_cuda()
