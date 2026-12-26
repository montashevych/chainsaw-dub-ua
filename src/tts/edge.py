from __future__ import annotations

import asyncio
import concurrent.futures
from pathlib import Path
from typing import Callable

from src.models import EDGE_VOICES, Segment


def _run_coro_safely(coro):
    """Run an async coroutine cleanly even if the caller thread already has an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _pick_edge_voice(seg: Segment, voice_mode: str) -> str:
    if voice_mode == "edge_male":
        return EDGE_VOICES["male"]
    if voice_mode == "edge_female":
        return EDGE_VOICES["female"]
    return EDGE_VOICES.get(seg.gender, EDGE_VOICES["male"])


async def _synthesize_edge_one(
    seg: Segment,
    voice_name: str,
    out_path: Path,
    semaphore: asyncio.Semaphore,
) -> Path:
    import edge_tts

    text = seg.translated_text.strip()
    if not text:
        return out_path

    async with semaphore:
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice_name)
                await communicate.save(str(out_path))
                if out_path.exists() and out_path.stat().st_size > 200:
                    return out_path
                raise RuntimeError("Отримано порожній аудіофайл від Edge TTS.")
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    await asyncio.sleep(1.5 * attempt)
        raise RuntimeError(f"Помилка Edge TTS на репліці #{seg.id}: {last_err}")


async def _synthesize_edge_all(
    segments: list[Segment],
    voice_mode: str,
    work_dir: Path,
    progress_cb: Callable[[float], None] | None,
) -> None:
    semaphore = asyncio.Semaphore(4)
    total = len(segments)
    completed = 0

    async def worker(seg: Segment) -> None:
        nonlocal completed
        voice = _pick_edge_voice(seg, voice_mode)
        out_mp3 = work_dir / f"seg_{seg.id:05d}.mp3"
        if seg.translated_text.strip():
            await _synthesize_edge_one(seg, voice, out_mp3, semaphore)
            seg.audio_path = out_mp3
        else:
            seg.audio_path = None
        completed += 1
        if progress_cb and total > 0:
            progress_cb(completed / total)

    await asyncio.gather(*(worker(seg) for seg in segments))
