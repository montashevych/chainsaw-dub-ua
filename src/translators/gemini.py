from __future__ import annotations

import json
import time
from typing import Callable

from src.models import Segment
from src.translators.common import TranslationBatch, _build_system_prompt


def make_genai_client(api_key: str):
    """Create a google-genai Client supporting both AI Studio (AIza...) and Vertex AI Express (AQ.A...) keys."""
    from google import genai

    cleaned = api_key.strip()
    if cleaned.startswith("AQ."):
        return genai.Client(vertexai=True, api_key=cleaned)
    return genai.Client(api_key=cleaned)


def translate_with_gemini(
    segments: list[Segment],
    api_key: str,
    source_language: str,
    gemini_model: str = "gemini-3.5-flash-lite",
    glossary: str = "",
    batch_size: int = 40,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Segment]:
    """Translate transcript segments to Ukrainian in context-aware batches using Gemini API."""
    if not api_key or not api_key.strip():
        raise ValueError(
            "Для режиму «Google Gemini API» потрібен API-ключ із https://aistudio.google.com/apikey. "
            "Або перемкніть «Двигун перекладу» на «Локально на GPU: NLLB-200» — він працює взагалі без ключа!"
        )

    from google.genai import types

    def emit(msg: str) -> None:
        if log:
            log(msg)

    client = make_genai_client(api_key)
    system_instruction = _build_system_prompt(source_language, glossary)

    total_batches = (len(segments) + batch_size - 1) // batch_size
    emit(f"Переклад {len(segments)} реплік через {gemini_model} ({total_batches} пакетів)...")

    context_tail: list[dict] = []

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
            max_chars = max(14, int(available_sec * 16))
            payload.append(
                {
                    "id": seg.id,
                    "sec": round(seg.duration, 2),
                    "max_chars": max_chars,
                    "text": seg.text,
                }
            )

        user_prompt_parts = []
        if context_tail:
            user_prompt_parts.append(
                "Попередні репліки (лише для контексту, НЕ включай їх у відповідь):\n"
                + json.dumps(context_tail, ensure_ascii=False)
            )
        user_prompt_parts.append(
            "Переклади цей пакет реплік українською:\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        user_prompt = "\n\n".join(user_prompt_parts)

        parsed = _call_gemini_with_retry(
            client=client,
            model=gemini_model,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            emit=emit,
            types_module=types,
        )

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
            emit(f"Увага: у пакеті {batch_idx + 1} не знайдено {missing} реплік у відповіді, використано оригінал.")

        context_tail = [
            {"orig": s.text, "uk": s.translated_text, "role": s.role}
            for s in batch[-4:]
        ]

        emit(f"Перекладено пакет {batch_idx + 1}/{total_batches}.")
        if progress_cb:
            progress_cb((batch_idx + 1) / total_batches)

    return segments


def _call_gemini_with_retry(
    client,
    model: str,
    system_instruction: str,
    user_prompt: str,
    emit: Callable[[str], None],
    types_module,
    max_attempts: int = 5,
) -> TranslationBatch:
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types_module.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                    response_mime_type="application/json",
                    response_schema=TranslationBatch,
                ),
            )
            if response.parsed is not None:
                return response.parsed
            if response.text:
                return TranslationBatch.model_validate_json(response.text)
            raise RuntimeError("Порожня відповідь від Gemini API.")
        except Exception as exc:
            last_error = exc
            err_str = str(exc)
            is_retryable = any(
                code in err_str
                for code in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE_EXCEEDED")
            )
            if not is_retryable or attempt == max_attempts:
                break
            wait_sec = min(45, 5 * (2 ** (attempt - 1)))
            emit(f"Ліміт або тимчасова помилка Gemini API (спроба {attempt}/{max_attempts}), пауза {wait_sec} с...")
            time.sleep(wait_sec)

    raise RuntimeError(
        f"Помилка перекладу через Gemini API: {last_error}\n"
        "Порада: перемкніть «Двигун перекладу» на «Локально на GPU: NLLB-200», щоб перекладати без API-ключа."
    )
