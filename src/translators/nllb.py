from __future__ import annotations

from typing import Callable

from src.config import clear_cuda_cache as _clear_cuda
from src.models import Segment
from src.translators.common import (
    NLLB_LANG_CODES,
    NLLB_MODELS,
    _apply_glossary_post,
    _heuristic_gender,
    _parse_glossary_pairs,
)


def translate_with_local_nllb(
    segments: list[Segment],
    source_language: str,
    backend_key: str = "local_nllb_1.3b",
    glossary: str = "",
    batch_size: int = 16,
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[Segment]:
    """100% local GPU neural translation via Meta NLLB-200 (no API key or internet after download)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    def emit(msg: str) -> None:
        if log:
            log(msg)

    model_id = NLLB_MODELS.get(backend_key, NLLB_MODELS["local_nllb_1.3b"])
    src_nllb = NLLB_LANG_CODES.get(source_language.lower(), "eng_Latn")
    tgt_nllb = "ukr_Cyrl"

    if src_nllb == tgt_nllb:
        emit("Виявлена мова вже українська — переклад пропущено.")
        for s in segments:
            s.translated_text = s.text
        return segments

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    emit(f"Завантаження локального перекладача '{model_id}' на {device.upper()} ({src_nllb} → {tgt_nllb})...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang=src_nllb)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    tgt_token_id = tokenizer.convert_tokens_to_ids(tgt_nllb)
    glossary_pairs = _parse_glossary_pairs(glossary)

    try:
        total = len(segments)
        emit(f"Локальний переклад {total} реплік на {device.upper()} (без API-ключа)...")
        prev_gender: Literal["male", "female"] = "male"

        for start_i in range(0, total, batch_size):
            batch = segments[start_i : start_i + batch_size]
            texts = [s.text for s in batch]

            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)

            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    forced_bos_token_id=tgt_token_id,
                    max_new_tokens=256,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                )

            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for seg, uk_text in zip(batch, decoded):
                cleaned = _apply_glossary_post(uk_text.strip(), glossary_pairs)
                seg.translated_text = cleaned or seg.text
                prev_gender = _heuristic_gender(seg.text, source_language, prev_gender)
                seg.gender = prev_gender
                seg.role = "female_1" if prev_gender == "female" else "male_1"

            done = min(total, start_i + len(batch))
            if progress_cb and total > 0:
                progress_cb(done / total)

        emit(f"Локальний переклад завершено ({total} реплік).")
        return segments
    finally:
        del model
        del tokenizer
        _clear_cuda()
