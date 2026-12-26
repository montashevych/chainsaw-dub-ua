from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from src.models import Segment
from src.translators.common import (
    TranslationBatch,
    _build_system_prompt,
    _extract_json_batch,
    _normalize_openai_base,
)


def _get_loaded_lmstudio_models() -> list[str]:
    """Query `lms ps --json` (or text) to see which models are actively loaded in LM Studio."""
    lms_bin = shutil.which("lms")
    if not lms_bin:
        candidate = Path.home() / ".lmstudio" / "bin" / "lms.exe"
        if candidate.exists():
            lms_bin = str(candidate)
    if not lms_bin:
        return []
    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            [lms_bin, "ps", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.5,
            **kwargs,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            if isinstance(data, list):
                ids = [
                    str(item.get("identifier") or item.get("modelKey") or item.get("id") or "")
                    for item in data
                    if isinstance(item, dict)
                ]
                return [i for i in ids if i and "embed" not in i.lower()]
    except Exception:
        pass
    return []


def _rank_lmstudio_model(model_id: str, loaded_set: set[str]) -> tuple[int, int, int]:
    """Rank models so actively loaded & general-purpose instruct LLMs beat translategemma/embed."""
    low = model_id.lower()
    is_loaded = 0 if model_id in loaded_set else 1
    is_bad_for_json = 1 if any(k in low for k in ("embed", "translategemma", "hunyuan-mt", "whisper", "rerank")) else 0
    # Extract approximate parameter size in billions (prefer larger 9b/12b/14b over 4b)
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", low)
    size_b = int(float(m.group(1)) * 10) if m else 0
    return (is_bad_for_json, is_loaded, -size_b)


def list_lmstudio_models(base_url: str = "http://127.0.0.1:1234") -> list[str]:
    """Return models from LM Studio sorted with actively loaded & general-purpose LLMs first."""
    url = _normalize_openai_base(base_url) + "/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m["id"] for m in data.get("data", []) if m.get("id")]
        chat_models = [m for m in models if "embed" not in m.lower()] or models
        loaded_set = set(_get_loaded_lmstudio_models())
        return sorted(chat_models, key=lambda mid: _rank_lmstudio_model(mid, loaded_set))
    except Exception:
        return []


def unload_lmstudio_models(log: Callable[[str], None] | None = None) -> bool:
    """Unload models from LM Studio VRAM via `lms unload --all` so Whisper/Demucs/TTS never OOM."""
    lms_bin = shutil.which("lms")
    if not lms_bin:
        candidate = Path.home() / ".lmstudio" / "bin" / "lms.exe"
        if candidate.exists():
            lms_bin = str(candidate)
    if not lms_bin:
        return False

    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            [lms_bin, "unload", "--all"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            **kwargs,
        )
        if res.returncode == 0:
            time.sleep(0.8)  # Allow CUDA driver to reclaim memory
            if log:
                log("VRAM звільнено: тимчасово вивантажено моделі LM Studio (JIT підвантажить назад автоматично).")
            return True
    except Exception:
        pass
    return False


def resolve_lmstudio_model(
    base_url: str = "http://127.0.0.1:1234",
    requested_model: str = "",
) -> str:
    """Determine the target LM Studio model ID before any VRAM unload."""
    available = list_lmstudio_models(base_url)
    requested = (requested_model or "").strip()
    if requested and not requested.startswith("Авто"):
        if available:
            if requested in available:
                return requested
            match = next((m for m in available if requested.lower() in m.lower()), None)
            if match:
                return match
        return requested
    return available[0] if available else ""


def _translate_batch_with_split(
    batch: list[Segment],
    next_start_map: dict[int, float],
    context_tail: list[dict],
    chat_url: str,
    chosen_model: str,
    system_instruction: str,
    schema: dict,
    emit: Callable[[str], None],
    flags: dict[str, bool],
) -> None:
    """Translate a batch via LM Studio; recursively split on JSON truncation so long movies never crash."""
    payload = []
    for seg in batch:
        next_start = next_start_map.get(seg.id, seg.end + 1.0)
        available_sec = max(seg.duration, min(seg.duration + 1.2, next_start - seg.start))
        payload.append(
            {
                "id": seg.id,
                "sec": round(seg.duration, 2),
                "max_chars": max(14, int(available_sec * 16)),
                "text": seg.text,
            }
        )

    user_parts = []
    if context_tail:
        user_parts.append(
            "Попередні репліки (лише контекст, НЕ включай їх у відповідь):\n"
            + json.dumps(context_tail, ensure_ascii=False)
        )
    user_parts.append(
        "Переклади цей пакет реплік українською та поверни ТІЛЬКИ валідний JSON:\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    parsed: TranslationBatch | None = None
    last_err: Exception | None = None
    max_attempts = 3 if len(batch) > 1 else 2

    for attempt in range(1, max_attempts + 1):
        req_body: dict = {
            "model": chosen_model,
            "messages": messages,
            "temperature": 0.25 if attempt == 1 else 0.1,
            "max_tokens": 4096,
            "stream": False,
        }
        if flags["use_reasoning_off"]:
            req_body["reasoning_effort"] = "none"
        if flags["use_json_schema"]:
            req_body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "translation_batch",
                    "strict": True,
                    "schema": schema,
                },
            }

        req = urllib.request.Request(
            chat_url,
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
            raw_content = resp_json["choices"][0]["message"]["content"]
            parsed = _extract_json_batch(raw_content)
            last_err = None
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 400 and flags["use_reasoning_off"]:
                flags["use_reasoning_off"] = False
                continue
            if exc.code == 400 and flags["use_json_schema"]:
                flags["use_json_schema"] = False
                emit("LM Studio: перемикання у сумісний JSON-режим для цієї моделі...")
                continue
            raise RuntimeError(f"Помилка запиту до LM Studio ({chat_url}): {last_err}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Немає з'єднання з LM Studio ({chat_url}): {exc}") from exc
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                emit(
                    f"LM Studio: некоректний/обрізаний JSON ({len(batch)} реплік, "
                    f"спроба {attempt}/{max_attempts}), повторюю..."
                )
                continue
            break

    if parsed is None:
        if len(batch) > 1:
            mid = len(batch) // 2
            emit(f"LM Studio: ділю проблемний пакет ({len(batch)} реплік) навпіл ({mid} + {len(batch) - mid})...")
            _translate_batch_with_split(
                batch[:mid], next_start_map, context_tail, chat_url, chosen_model, system_instruction, schema, emit, flags
            )
            sub_tail = [
                {"orig": s.text, "uk": s.translated_text, "role": s.role}
                for s in batch[max(0, mid - 4) : mid]
                if s.translated_text.strip()
            ]
            _translate_batch_with_split(
                batch[mid:], next_start_map, sub_tail or context_tail, chat_url, chosen_model, system_instruction, schema, emit, flags
            )
            return

        # Single-line fallback: never crash a 2-hour movie over 1 stubborn line
        seg = batch[0]
        seg.translated_text = seg.text
        seg.role = "male_1"
        seg.gender = "male"
        emit(f"LM Studio: не вдалося розібрати JSON для репліки #{seg.id}, залишено оригінал ({last_err}).")
        return

    by_id = {line.id: line for line in parsed.lines}
    missing = 0
    for seg in batch:
        item = by_id.get(seg.id)
        if item and item.uk.strip():
            seg.translated_text = item.uk.strip()
            seg.role = item.role
            seg.gender = "female" if item.role.startswith("female") else "male"
        else:
            missing += 1
            seg.translated_text = seg.text
            seg.role = "male_1"
            seg.gender = "male"

    if missing:
        emit(f"LM Studio: у підпакеті пропущено {missing} реплік, використано оригінал.")


def translate_with_lmstudio(
    segments: list[Segment],
    source_language: str,
    lmstudio_url: str = "http://127.0.0.1:1234",
    lmstudio_model: str = "",
    glossary: str = "",
    batch_size: int = 20,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    on_batch_done: Callable[[list[Segment]], None] | None = None,
) -> list[Segment]:
    """100% local LLM dubbing translation via LM Studio OpenAI-compatible local server."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    base = _normalize_openai_base(lmstudio_url)
    chosen_model = resolve_lmstudio_model(lmstudio_url, lmstudio_model)
    if not chosen_model:
        raise RuntimeError(
            f"Не вдалося підключитися до LM Studio за адресою {base} або не знайдено жодної моделі. "
            "Відкрийте LM Studio → Model Server → завантажте модель і увімкніть Status: Running."
        )

    system_instruction = _build_system_prompt(source_language, glossary)
    total_batches = (len(segments) + batch_size - 1) // batch_size
    emit(f"Локальний переклад {len(segments)} реплік через LM Studio '{chosen_model}' ({total_batches} пакетів)...")

    chat_url = base + "/chat/completions"
    schema = TranslationBatch.model_json_schema()
    next_start_map = {
        segments[i].id: (segments[i + 1].start if i + 1 < len(segments) else segments[i].end + 1.0)
        for i in range(len(segments))
    }
    flags = {"use_json_schema": True, "use_reasoning_off": True}
    context_tail: list[dict] = []

    for batch_idx in range(total_batches):
        start_i = batch_idx * batch_size
        batch = segments[start_i : start_i + batch_size]

        # Skip batches already translated (checkpoint resume)
        if all(s.translated_text.strip() for s in batch):
            context_tail = [
                {"orig": s.text, "uk": s.translated_text, "role": s.role}
                for s in batch[-4:]
            ]
            emit(f"LM Studio: пакет {batch_idx + 1}/{total_batches} вже перекладено (з чекпоінту).")
            if progress_cb:
                progress_cb((batch_idx + 1) / total_batches)
            continue

        _translate_batch_with_split(
            batch=batch,
            next_start_map=next_start_map,
            context_tail=context_tail,
            chat_url=chat_url,
            chosen_model=chosen_model,
            system_instruction=system_instruction,
            schema=schema,
            emit=emit,
            flags=flags,
        )

        if on_batch_done:
            on_batch_done(segments)

        context_tail = [
            {"orig": s.text, "uk": s.translated_text, "role": s.role}
            for s in batch[-4:]
        ]
        emit(f"LM Studio: перекладено пакет {batch_idx + 1}/{total_batches}.")
        if progress_cb:
            progress_cb((batch_idx + 1) / total_batches)

    return segments
