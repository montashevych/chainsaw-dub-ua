from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable

from src.models import Segment
from src.translators.common import (
    TranslationBatch,
    _build_system_prompt,
    _extract_json_batch,
)


def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Return list of locally installed Ollama model names, or [] if Ollama is unavailable."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def unload_ollama_model(
    model: str,
    ollama_url: str = "http://127.0.0.1:11434",
    log: Callable[[str], None] | None = None,
) -> bool:
    """Immediately unload an Ollama model from VRAM via keep_alive: 0."""
    target = (model or "").strip()
    if not target:
        return False
    url = ollama_url.rstrip("/") + "/api/generate"
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": target, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
        if log:
            log(f"VRAM звільнено: вивантажено модель Ollama '{target}'.")
        return True
    except Exception:
        return False


def translate_with_ollama(
    segments: list[Segment],
    source_language: str,
    ollama_model: str = "gemma3:12b",
    ollama_url: str = "http://127.0.0.1:11434",
    glossary: str = "",
    batch_size: int = 20,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Segment]:
    """100% local LLM dubbing translation via Ollama HTTP API."""
    def emit(msg: str) -> None:
        if log:
            log(msg)

    installed = list_ollama_models(ollama_url)
    if not installed:
        raise RuntimeError(
            f"Не вдалося підключитися до Ollama за адресою {ollama_url}. "
            "Запустіть Ollama (https://ollama.com) або виберіть вбудований локальний перекладач «NLLB-200»."
        )

    chosen_model = ollama_model.strip() or installed[0]
    if chosen_model not in installed:
        # Allow matching prefix (e.g. 'gemma3:12b' vs 'gemma3:12b-it-q4_K_M')
        match = next((m for m in installed if m.startswith(chosen_model)), None)
        if match:
            chosen_model = match
        else:
            emit(f"Модель '{chosen_model}' не знайдена в Ollama, використано '{installed[0]}'.")
            chosen_model = installed[0]

    system_instruction = _build_system_prompt(source_language, glossary)
    total_batches = (len(segments) + batch_size - 1) // batch_size
    emit(f"Локальний переклад {len(segments)} реплік через Ollama '{chosen_model}' ({total_batches} пакетів)...")

    context_tail: list[dict] = []
    chat_url = ollama_url.rstrip("/") + "/api/chat"
    schema = TranslationBatch.model_json_schema()

    for batch_idx in range(total_batches):
        start_i = batch_idx * batch_size
        batch = segments[start_i : start_i + batch_size]

        payload = []
        for idx, seg in enumerate(batch):
            next_start = (
                segments[start_i + idx + 1].start
                if (start_i + idx + 1) < len(segments)
                else seg.end + 1.0
            )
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
                "Попередні репліки (лише контекст):\n"
                + json.dumps(context_tail, ensure_ascii=False)
            )
        user_parts.append(
            "Переклади цей пакет реплік українською:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        parsed: TranslationBatch | None = None
        last_err: Exception | None = None
        use_think_false = True
        for attempt in range(1, 4):
            req_body: dict = {
                "model": chosen_model,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0.25 if attempt == 1 else 0.1},
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": "\n\n".join(user_parts)},
                ],
            }
            if use_think_false:
                req_body["think"] = False
            if batch_idx == total_batches - 1:
                req_body["keep_alive"] = 0

            req = urllib.request.Request(
                chat_url,
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                content = resp_json.get("message", {}).get("content", "")
                parsed = _extract_json_batch(content)
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 400 and use_think_false:
                    use_think_false = False
                    continue
                raise RuntimeError(f"Помилка запиту до Ollama ({chat_url}, HTTP {exc.code}): {exc}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Помилка з'єднання з Ollama: {exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    emit(f"Ollama: некоректний JSON у відповіді (спроба {attempt}/3), повторюю запит...")
                    continue
                break

        if last_err is not None or parsed is None:
            raise RuntimeError(f"Помилка розбору відповіді Ollama ({chat_url}): {last_err}")

        by_id = {line.id: line for line in parsed.lines}

        for seg in batch:
            item = by_id.get(seg.id)
            if item and item.uk.strip():
                seg.translated_text = item.uk.strip()
                seg.role = item.role
                seg.gender = "female" if item.role.startswith("female") else "male"
            else:
                seg.translated_text = seg.text
                seg.role = "male_1"
                seg.gender = "male"

        context_tail = [
            {"orig": s.text, "uk": s.translated_text, "role": s.role}
            for s in batch[-4:]
        ]
        emit(f"Ollama: перекладено пакет {batch_idx + 1}/{total_batches}.")
        if progress_cb:
            progress_cb((batch_idx + 1) / total_batches)

    unload_ollama_model(chosen_model, ollama_url, log=emit)
    return segments
