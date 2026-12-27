from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable

from src.models import Segment
from src.translators.common import (
    TranslationBatch,
    _build_system_prompt,
    _extract_json_batch,
    _normalize_openai_base,
)


def translate_with_openai_compatible(
    segments: list[Segment],
    source_language: str,
    api_url: str = "https://api.openai.com/v1",
    api_key: str = "",
    model: str = "gpt-4o-mini",
    glossary: str = "",
    batch_size: int = 20,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Segment]:
    """Translate via any OpenAI-compatible API (OpenAI, OpenRouter, DeepSeek, Groq, etc.)."""

    def emit(msg: str) -> None:
        if log:
            log(msg)

    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(
            "Для OpenAI-сумісного API потрібно вказати API-ключ, "
            "або перемкнути «Двигун перекладу» на локальний LM Studio / NLLB-200."
        )

    base = _normalize_openai_base(api_url or "https://api.openai.com/v1")
    chosen_model = (model or "gpt-4o-mini").strip()
    chat_url = base + "/chat/completions"
    system_instruction = _build_system_prompt(source_language, glossary)
    total_batches = (len(segments) + batch_size - 1) // batch_size
    emit(f"Переклад {len(segments)} реплік через {base} (модель '{chosen_model}', {total_batches} пакетів)...")

    schema = TranslationBatch.model_json_schema()
    context_tail: list[dict] = []
    use_json_schema = True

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
        for attempt in range(1, 5):
            req_body: dict = {
                "model": chosen_model,
                "messages": messages,
                "temperature": 0.25 if attempt == 1 else 0.1,
                "stream": False,
            }
            if use_json_schema:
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
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "HTTP-Referer": "https://github.com/montashevych/chainsaw-dub-ua",
                    "X-Title": "Chainsaw Dub UA",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                raw_content = resp_json["choices"][0]["message"]["content"]
                parsed = _extract_json_batch(raw_content)
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (400, 422) and use_json_schema:
                    use_json_schema = False
                    emit("OpenAI-сумісний API: перемикання на сумісний JSON-промпт для цієї моделі...")
                    continue
                if exc.code in (429, 500, 502, 503) and attempt < 4:
                    wait_sec = min(40, 4 * (2 ** (attempt - 1)))
                    emit(f"OpenAI-сумісний API: HTTP {exc.code} (спроба {attempt}/4), пауза {wait_sec} с...")
                    time.sleep(wait_sec)
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Помилка API перекладу ({chat_url}, HTTP {exc.code}): {detail or exc}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    emit(f"OpenAI-сумісний API: некоректний JSON або мережева помилка (спроба {attempt}/4), повтор...")
                    continue
                break

        if last_err is not None or parsed is None:
            raise RuntimeError(f"Помилка запиту до API перекладу ({chat_url}): {last_err}")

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
            emit(f"API перекладу: у пакеті {batch_idx + 1} пропущено {missing} реплік, використано оригінал.")

        context_tail = [
            {"orig": s.text, "uk": s.translated_text, "role": s.role}
            for s in batch[-4:]
        ]
        emit(f"API перекладу: перекладено пакет {batch_idx + 1}/{total_batches}.")
        if progress_cb:
            progress_cb((batch_idx + 1) / total_batches)

    return segments
