from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.models import Segment


class TranslatedLine(BaseModel):
    id: int = Field(description="Exact segment id from the input list")
    uk: str = Field(description="Natural spoken Ukrainian dubbing translation")
    role: Literal["male_1", "male_2", "female_1", "female_2"] = Field(
        default="male_1",
        description=(
            "Character voice slot: male_1 (main/older male), male_2 (second/younger male), "
            "female_1 (main/younger female), female_2 (second/older female)"
        ),
    )


class TranslationBatch(BaseModel):
    lines: list[TranslatedLine]


LANG_NAMES = {
    "ja": "японської",
    "ko": "корейської",
    "en": "англійської",
    "th": "тайської",
    "zh": "китайської",
}

NLLB_LANG_CODES = {
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "en": "eng_Latn",
    "th": "tha_Thai",
    "zh": "zho_Hans",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
}

NLLB_MODELS = {
    "local_nllb_1.3b": "facebook/nllb-200-distilled-1.3B",
    "local_nllb_600m": "facebook/nllb-200-distilled-600M",
}


def _parse_glossary_pairs(glossary: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw_line in (glossary or "").splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        left, right = line.split("=", 1)
        left, right = left.strip(), right.strip()
        if left and right:
            pairs.append((left, right))
    return pairs


def _apply_glossary_post(text: str, pairs: list[tuple[str, str]]) -> str:
    out = text
    for src_term, dst_term in pairs:
        out = re.sub(re.escape(src_term), dst_term, out, flags=re.IGNORECASE)
    return out


def _heuristic_gender(orig_text: str, source_lang: str, prev_gender: Literal["male", "female"]) -> Literal["male", "female"]:
    """Simple speech-style gender hint for Japanese/Korean when using non-LLM NLLB."""
    t = orig_text.strip()
    if source_lang == "ja":
        if any(tok in t for tok in ("あたし", "わたし", "わよ", "かしら", "なのよ", "だわ")):
            return "female"
        if any(tok in t for tok in ("俺", "おれ", "僕", "ぼく", "だぜ", "だぞ", "なんだよな")):
            return "male"
    elif source_lang == "ko":
        if any(tok in t for tok in ("오빠", "언니")):
            return "female"
        if any(tok in t for tok in ("형", "누나")):
            return "male"
    return prev_gender


def _build_system_prompt(source_lang: str, glossary: str) -> str:
    lang_label = LANG_NAMES.get(source_lang, f"мови ({source_lang})")
    glossary_block = ""
    if glossary.strip():
        glossary_block = (
            "\n\nОбов'язковий словник імен і термінів (дотримуйся цих варіантів):\n"
            f"{glossary.strip()}"
        )

    return (
        f"Ти — професійний перекладач та адаптатор озвучки з {lang_label} на живу, природну українську мову.\n"
        "Твоє завдання — перекласти репліки для озвучування відео (дубляж / закадровий переклад).\n\n"
        "Правила:\n"
        "1. Перекладай природною розмовною українською — без кальок, канцеляризмів і дослівного машинного стилю.\n"
        "2. Адаптуй японські/корейські звертання, емоції, вигуки та ідіоми так, щоб вони природно звучали українською.\n"
        "3. У кожній репліці вказано `max_chars` — орієнтовна довжина тексту, щоб озвучка встигла у таймінг. "
        "Намагайся не перевищувати `max_chars` суттєво, формулюй влучно й лаконічно.\n"
        "4. Пиши ТІЛЬКИ те, що має бути вимовлене вголос: без дужок, без пояснень перекладача, без емодзі.\n"
        "5. Зберігай усі числа словами або зрозуміло для диктора, скорочення розкривай, якщо так легше читати вголос.\n"
        "6. Визнач `role` ('male_1', 'male_2', 'female_1' або 'female_2') для кожної репліки за контекстом, "
        "звертаннями та зміною співрозмовників у діалозі:\n"
        "   - `male_1` — основний або старший чоловічий голос\n"
        "   - `male_2` — другий або молодший чоловічий голос\n"
        "   - `female_1` — основний або молодший жіночий голос\n"
        "   - `female_2` — другий або старший жіночий голос (літня жінка, бабуся, мати)\n"
        "   Тримай один і той самий `role` за тим самим персонажем у сусідніх репліках; якщо незрозуміло — 'male_1'.\n"
        "7. Поверни JSON строго у форматі {\"lines\": [{\"id\": 1, \"uk\": \"...\", \"role\": \"male_1\"}]} "
        "для кожного `id` із вхідного списку, не пропускай і не об'єднуй `id`."
        f"{glossary_block}"
    )


def _normalize_openai_base(base_url: str) -> str:
    url = (base_url or "http://127.0.0.1:1234").strip().rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def _extract_json_batch(raw_text: str) -> TranslationBatch:
    """Parse TranslationBatch cleanly even if a local LLM adds <think>, fences, or trailing text."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned

    # First try strict Pydantic validation on candidate
    try:
        return TranslationBatch.model_validate_json(candidate)
    except Exception:
        pass

    # Use JSONDecoder.raw_decode from the first '{' to cleanly ignore any trailing characters!
    decoder = json.JSONDecoder()
    idx = candidate.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(candidate, idx)
            if isinstance(obj, dict) and "lines" in obj:
                return TranslationBatch.model_validate(obj)
        except Exception:
            pass
        idx = candidate.find("{", idx + 1)

    # Final fallback: raise informative Pydantic error on the trimmed slice
    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = candidate[first_brace : last_brace + 1]
    return TranslationBatch.model_validate_json(candidate)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(segments: list[Segment], output_path: Path, translated: bool = True) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.translated_text if translated else seg.text
        blocks.append(
            f"{idx}\n"
            f"{_format_srt_timestamp(seg.start)} --> {_format_srt_timestamp(seg.end)}\n"
            f"{text.strip()}\n"
        )
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    return output_path
