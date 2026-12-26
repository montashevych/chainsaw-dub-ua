from __future__ import annotations

import gc
import os
import re
import time
import warnings
from pathlib import Path
from typing import Callable
from unicodedata import normalize

import numpy as np
import soundfile as sf

from src.config import clear_cuda_cache as _clear_cuda
from src.models import Segment


def _split_uk_parts(text: str) -> list[str]:
    text = re.sub(r"(\w+[^.,!:?\-])\n", r"\1. ", text)
    text = text.replace("\n", " ").strip()
    if not text:
        return []
    split_symbols = ".?!:"
    parts = [""]
    idx = 0
    last = len(text) - 1
    for i, ch in enumerate(text):
        parts[idx] += ch
        if ch in split_symbols and i < last and text[i + 1] == " ":
            if len(parts[idx]) <= 95:
                continue
            idx += 1
            parts.append("")
    return [p.strip() for p in parts if p.strip()]


def _prepare_holos_ipa(text: str, stressify, stress_accent: str, ipa_fn) -> list[str]:
    chunks: list[str] = []
    for part in _split_uk_parts(text):
        t = part.replace('"', "").replace("«", "").replace("»", "").strip()
        if not t:
            continue
        t = t.replace("+", stress_accent)
        t = normalize("NFKC", t)
        t = re.sub(r"[᠆‐‑‒–—―⁻₋−⸺⸻]", "-", t)
        if t[-1] not in ".?!:-…":
            t += "."
        t = re.sub(r" - ", ": ", t)
        stressed = stressify(t)
        ps = ipa_fn(stressed)
        if ps and ps.strip():
            chunks.append(ps.strip())
    return chunks


def _synthesize_holos_text(
    model,
    voice,
    text: str,
    stressify,
    stress_accent: str,
    ipa_fn,
    speed: float = 1.0,
) -> np.ndarray | None:
    import torch

    ipa_chunks = _prepare_holos_ipa(text, stressify, stress_accent, ipa_fn)
    if not ipa_chunks:
        return None

    wav_parts = []
    with torch.no_grad():
        for ps in ipa_chunks:
            wav = model.generate(ps, voice, speed=speed).squeeze()
            if wav.numel() > 0:
                wav_parts.append(wav.detach().cpu().numpy().astype(np.float32))

    if not wav_parts:
        return None

    data = np.concatenate(wav_parts)
    peak = float(np.max(np.abs(data)))
    if peak > 1e-5:
        data = (data / peak) * 0.92

    # Gentle 8 ms fade-in/out + 15 ms leading silence so opening consonants (e.g. "Все") never click
    fade = min(192, data.shape[0] // 4)
    if fade > 1:
        data = data.copy()
        data[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        data[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    lead_pad = np.zeros(360, dtype=np.float32)
    data = np.concatenate([lead_pad, data])
    return data


def _stabilize_cloned_embedding(raw_emb, studio_voices: dict):
    """Blend cloned embedding slightly toward the closest studio voice manifold to avoid artifacts."""
    import torch

    if not isinstance(raw_emb, torch.Tensor) or not studio_voices:
        return raw_emb

    raw_f = raw_emb.detach().cpu().float()
    raw_norm = raw_f.norm()
    if raw_norm < 1e-6:
        return raw_emb
    raw_unit = raw_f / raw_norm

    best_studio = None
    best_sim = -2.0
    for val in studio_voices.values():
        if not isinstance(val, torch.Tensor):
            continue
        cand = val.detach().cpu().float().squeeze()
        if cand.shape != raw_f.shape:
            continue
        cand_norm = cand.norm()
        if cand_norm < 1e-6:
            continue
        sim = float(torch.dot(raw_unit, cand / cand_norm))
        if sim > best_sim:
            best_sim = sim
            best_studio = cand

    if best_studio is None:
        return raw_emb

    best_studio_norm = best_studio.norm()
    best_studio_unit = best_studio / (best_studio_norm + 1e-8)
    blended = 0.82 * raw_unit + 0.18 * best_studio_unit
    blended = (blended / (blended.norm() + 1e-8)) * best_studio_norm
    return blended.to(dtype=raw_emb.dtype, device=raw_emb.device)


def _build_actor_clone_embeddings(
    segments: list[Segment],
    actor_source_wav: Path,
    work_dir: Path,
    device: str,
    emit: Callable[[str], None],
    clone_skip_seconds: float = 15.0,
) -> dict[int, object]:
    """Build at most 2 rock-steady cloned voices (1 male, 1 female) from up to 14s of clean speech."""
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from holos.models import VoiceEncoder

    skip_s = max(0.0, float(clone_skip_seconds or 0.0))
    emit(f"Аналіз тембрів акторів із відео (1 голос на стать, ігноруємо перші {int(skip_s)} с заставки)...")
    gc.collect()
    clips_dir = work_dir / "_actor_refs"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Group candidate segments by gender, preferring real dialogue after the intro skip window
    by_gender: dict[str, list[Segment]] = {"male": [], "female": []}
    for seg in segments:
        g = "female" if seg.gender == "female" else "male"
        by_gender[g].append(seg)

    gender_embs: dict[str, torch.Tensor] = {}
    encoder = VoiceEncoder("patriotyk/HolosTTS", device=device)

    try:
        with sf.SoundFile(str(actor_source_wav)) as af:
            sample_rate = int(af.samplerate)
            total_samples = len(af)
            gap_frames = int(0.05 * sample_rate)
            max_ref_frames = int(14.0 * sample_rate)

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
                    accum += take
                    if accum >= max_ref_frames:
                        break

                if not ref_parts:
                    continue

                combined = np.concatenate(ref_parts, axis=0)
                ref_path = clips_dir / f"gender_{g}_ref.wav"
                sf.write(str(ref_path), combined.astype(np.float32), sample_rate, subtype="PCM_16")
                try:
                    emb = encoder.encode(str(ref_path)).squeeze(0).detach().cpu().float()
                    if emb.numel() > 0 and torch.isfinite(emb).all():
                        gender_embs[g] = emb
                except Exception:
                    continue
    finally:
        del encoder
        _clear_cuda()

    if not gender_embs:
        emit("Не вдалося зняти чистий зразок голосу з аудіо — використано студійні голоси.")
        return {}

    result: dict[int, object] = {}
    for seg in segments:
        g = "female" if seg.gender == "female" else "male"
        if g in gender_embs:
            result[seg.id] = gender_embs[g]
        else:
            # Fall back to the other extracted gender voice if this gender has no >=0.65s clip
            other = "male" if g == "female" else "female"
            if other in gender_embs:
                result[seg.id] = gender_embs[other]

    labels = []
    if "male" in gender_embs:
        labels.append("чоловічий")
    if "female" in gender_embs:
        labels.append("жіночий")
    emit(f"Знято стабільні тембри з фільму для: {', '.join(labels)} (без перестрибування голосів).")
    return result


def _synthesize_holos_all(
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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from holos.models import HolosTTS, VoiceEncoder
        from ipa_uk import ipa
        from ukrainian_word_stress import StressSymbol, Stressifier

    device = "cuda" if torch.cuda.is_available() else "cpu"

    actor_embeddings: dict[int, object] = {}
    if voice_mode == "holos_auto_clone" and actor_source_wav and actor_source_wav.exists():
        actor_embeddings = _build_actor_clone_embeddings(
            segments=segments,
            actor_source_wav=actor_source_wav,
            work_dir=work_dir,
            device=device,
            emit=emit,
            clone_skip_seconds=clone_skip_seconds,
        )

    cloned_voice_tensor = None
    if voice_mode == "holos_clone":
        if not clone_audio_path or not Path(clone_audio_path).exists():
            raise ValueError(
                "Для режиму «Клонування голосу» завантажте аудіозразок (5–15 с чистого мовлення)."
            )
        emit(f"Клонування голосу зі зразка: {Path(clone_audio_path).name}...")
        encoder = VoiceEncoder("patriotyk/HolosTTS", device=device)
        try:
            cloned_voice_tensor = encoder.encode(str(clone_audio_path)).squeeze(0).cpu()
        finally:
            del encoder
            _clear_cuda()

    emit(f"Завантаження HolosTTS (StyleTTS2 v2) на {device.upper()}...")
    model = HolosTTS("patriotyk/HolosTTS", device=device)
    stressify = Stressifier()
    available_voices = list(model.voices.keys())

    # Stabilize cloned voice embeddings against the closest clean studio voice manifold
    if actor_embeddings:
        stabilized_cache: dict[int, object] = {}
        for sid, emb in list(actor_embeddings.items()):
            key = id(emb)
            if key not in stabilized_cache:
                stabilized_cache[key] = _stabilize_cloned_embedding(emb, model.voices)
            actor_embeddings[sid] = stabilized_cache[key]
    if cloned_voice_tensor is not None:
        cloned_voice_tensor = _stabilize_cloned_embedding(cloned_voice_tensor, model.voices)

    if male_voice not in available_voices:
        male_voice = available_voices[0]
    if male2_voice not in available_voices:
        male2_voice = male_voice
    if female_voice not in available_voices:
        female_voice = available_voices[0]
    if female2_voice not in available_voices:
        female2_voice = female_voice

    role_map = {
        "male_1": male_voice,
        "male_2": male2_voice,
        "female_1": female_voice,
        "female_2": female2_voice,
    }

    mode_desc = (
        "авто-клонування акторів"
        if voice_mode == "holos_auto_clone"
        else f"чол1={male_voice}, чол2={male2_voice}, жін1={female_voice}, жін2={female2_voice}"
    )
    emit(f"Озвучення {len(segments)} реплік українською через HolosTTS на {device.upper()} ({mode_desc})...")

    try:
        total = len(segments)
        for idx, seg in enumerate(segments, start=1):
            text = seg.translated_text.strip()
            if not text:
                seg.audio_path = None
                continue

            if voice_mode == "holos_auto_clone" and seg.id in actor_embeddings:
                chosen_voice = actor_embeddings[seg.id]
            elif voice_mode == "holos_clone" and cloned_voice_tensor is not None:
                chosen_voice = cloned_voice_tensor
            elif voice_mode == "holos_male":
                chosen_voice = male_voice
            elif voice_mode == "holos_female":
                chosen_voice = female_voice
            else:
                chosen_voice = role_map.get(
                    seg.role,
                    female_voice if seg.gender == "female" else male_voice,
                )

            wav = _synthesize_holos_text(
                model=model,
                voice=chosen_voice,
                text=text,
                stressify=stressify,
                stress_accent=StressSymbol.CombiningAcuteAccent,
                ipa_fn=ipa,
                speed=1.0,
            )
            if wav is not None and wav.size > 100:
                out_wav = work_dir / f"seg_{seg.id:05d}.wav"
                sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
                seg.audio_path = out_wav
            else:
                seg.audio_path = None

            if progress_cb and total > 0:
                progress_cb(idx / total)
    finally:
        del model
        _clear_cuda()


def preview_holos_voice(
    voice_name: str,
    sample_text: str = "Привіт! Ось так звучить мій живий український голос для перекладу відео.",
    clone_audio_path: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Quickly synthesize a short voice preview sample for the UI audition button."""
    import tempfile
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from holos.models import HolosTTS, VoiceEncoder
        from ipa_uk import ipa
        from ukrainian_word_stress import StressSymbol, Stressifier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HolosTTS("patriotyk/HolosTTS", device=device)
    stressify = Stressifier()
    try:
        voice: object = voice_name
        if clone_audio_path and Path(clone_audio_path).exists():
            encoder = VoiceEncoder("patriotyk/HolosTTS", device=device)
            try:
                voice = encoder.encode(str(clone_audio_path)).squeeze(0).cpu()
            finally:
                del encoder

        wav = _synthesize_holos_text(
            model=model,
            voice=voice,
            text=sample_text,
            stressify=stressify,
            stress_accent=StressSymbol.CombiningAcuteAccent,
            ipa_fn=ipa,
            speed=1.0,
        )
        if wav is None:
            raise RuntimeError("Не вдалося синтезувати зразок голосу.")

        out_folder = output_dir or Path(tempfile.gettempdir())
        out_folder.mkdir(parents=True, exist_ok=True)
        out_wav = out_folder / f"holos_preview_{int(time.time() * 1000)}.wav"
        sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
        return out_wav
    finally:
        del model
        _clear_cuda()
