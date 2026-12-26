from __future__ import annotations

from typing import Callable

from src.models import Segment
from src.translators.common import write_srt
from src.translators.lmstudio import (
    list_lmstudio_models,
    resolve_lmstudio_model,
    unload_lmstudio_models,
)
from src.translators.ollama import list_ollama_models, unload_ollama_model


def make_genai_client(api_key: str):
    """Lazy-import google-genai SDK only when Gemini API or Gemini TTS is used."""
    from src.translators.gemini import make_genai_client as _make

    return _make(api_key)


def translate_segments(
    segments: list[Segment],
    source_language: str,
    backend: str = "local_lmstudio",
    api_key: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
    lmstudio_url: str = "http://127.0.0.1:1234",
    lmstudio_model: str = "",
    ollama_model: str = "gemma3:12b",
    ollama_url: str = "http://127.0.0.1:11434",
    openai_api_url: str = "https://api.openai.com/v1",
    openai_api_key: str = "",
    openai_model: str = "gpt-4o-mini",
    glossary: str = "",
    log: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    on_batch_done: Callable[[list[Segment]], None] | None = None,
) -> list[Segment]:
    """Dispatch translation lazily so only the chosen backend module is imported."""
    if not segments:
        return segments

    if backend == "local_lmstudio":
        from src.translators.lmstudio import translate_with_lmstudio

        return translate_with_lmstudio(
            segments=segments,
            source_language=source_language,
            lmstudio_url=lmstudio_url,
            lmstudio_model=lmstudio_model,
            glossary=glossary,
            log=log,
            progress_cb=progress_cb,
            on_batch_done=on_batch_done,
        )
    if backend in ("local_nllb_1.3b", "local_nllb_600m"):
        from src.translators.nllb import translate_with_local_nllb

        return translate_with_local_nllb(
            segments=segments,
            source_language=source_language,
            backend_key=backend,
            glossary=glossary,
            log=log,
            progress_cb=progress_cb,
        )
    if backend == "local_ollama":
        from src.translators.ollama import translate_with_ollama

        return translate_with_ollama(
            segments=segments,
            source_language=source_language,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            glossary=glossary,
            log=log,
            progress_cb=progress_cb,
        )
    if backend == "openai_compatible":
        from src.translators.openai_compat import translate_with_openai_compatible

        return translate_with_openai_compatible(
            segments=segments,
            source_language=source_language,
            api_url=openai_api_url,
            api_key=openai_api_key,
            model=openai_model,
            glossary=glossary,
            log=log,
            progress_cb=progress_cb,
        )

    from src.translators.gemini import translate_with_gemini

    return translate_with_gemini(
        segments=segments,
        api_key=api_key,
        source_language=source_language,
        gemini_model=gemini_model,
        glossary=glossary,
        log=log,
        progress_cb=progress_cb,
    )


__all__ = [
    "list_lmstudio_models",
    "list_ollama_models",
    "make_genai_client",
    "resolve_lmstudio_model",
    "translate_segments",
    "unload_lmstudio_models",
    "unload_ollama_model",
    "write_srt",
]
