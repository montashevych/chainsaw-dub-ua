from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


SOURCE_LANGUAGES: dict[str, str | None] = {
    "Автовизначення": None,
    "Японська (ja)": "ja",
    "Корейська (ko)": "ko",
    "Англійська (en)": "en",
    "Тайська (th)": "th",
    "Китайська (zh)": "zh",
}

ASR_BACKENDS: dict[str, str] = {
    "Локально на GPU: faster-whisper + Silero VAD (рекомендовано)": "local_whisper",
    "Хмарний Whisper API: Groq / OpenAI (без навантаження на GPU)": "openai_compatible_asr",
}

TRANSLATION_BACKENDS: dict[str, str] = {
    "Локальна LLM: LM Studio (без ключа, рекомендовано)": "local_lmstudio",
    "Локально на GPU: NLLB-200 600M (без ключа, готовий одразу)": "local_nllb_600m",
    "Локально на GPU: NLLB-200 1.3B (без ключа, вища точність)": "local_nllb_1.3b",
    "Локальна LLM: Ollama (без ключа)": "local_ollama",
    "Google Gemini API (хмарний, потрібен API-ключ)": "gemini",
    "OpenAI-сумісний API: OpenAI / OpenRouter / DeepSeek / Groq (потрібен ключ)": "openai_compatible",
}

WHISPER_MODELS: dict[str, str] = {
    "large-v3-turbo (швидка, рекомендовано для RTX 5070)": "large-v3-turbo",
    "large-v3 (максимальна точність для японської/корейської)": "large-v3",
    "medium (легка)": "medium",
}

GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-pro",
    "gemini-2.5-flash",
]

DUBBING_MODES: dict[str, str] = {
    "Закадровий переклад (притишення оригіналу, швидко)": "voiceover",
    "Повний дубляж (видалення голосу через Demucs на GPU)": "demucs",
}

CHARACTER_ROLES = ("male_1", "male_2", "female_1", "female_2")

CHARACTER_ROLE_LABELS: dict[str, str] = {
    "male_1": "Чол. 1",
    "male_2": "Чол. 2",
    "female_1": "Жін. 1",
    "female_2": "Жін. 2",
}

VOICE_MODES: dict[str, str] = {
    "HolosTTS — Авто-клонування 2 голосів із відео: Чол. + Жін. (офлайн GPU, рекомендовано)": "holos_auto_clone",
    "HolosTTS — Студійні голоси: 4 голоси персонажів (офлайн GPU, швидко)": "holos_auto",
    "HolosTTS — Студійний чоловічий голос (офлайн GPU)": "holos_male",
    "HolosTTS — Студійний жіночий голос (офлайн GPU)": "holos_female",
    "HolosTTS — Клонування з мого аудіозразка (офлайн GPU)": "holos_clone",
    "Edge TTS — Авто: Остап + Поліна (онлайн, безкоштовно)": "edge_auto",
    "Edge TTS — Чоловічий Остап (онлайн)": "edge_male",
    "Edge TTS — Жіночий Поліна (онлайн)": "edge_female",
    "Google Gemini TTS (через API-ключ)": "gemini_tts",
    "Azure AI Speech TTS (500 тис. символів/міс безкоштовно, ключ + регіон)": "azure_tts",
    "Google Cloud TTS — WaveNet / Neural2 (1 млн символів/міс безкоштовно, API-ключ)": "gcloud_tts",
    "OpenAI TTS API (хмарний, 4 голоси, потрібен API-ключ)": "openai_tts",
    "ElevenLabs TTS API (хмарний, преміум якість, потрібен API-ключ)": "elevenlabs_tts",
}

HOLOS_MALE_VOICES: dict[str, str] = {
    "Speaker_42 (середній, виразний)": "Speaker_42",
    "Speaker_84 (глибокий, оксамитовий)": "Speaker_84",
    "Speaker_18 (молодший, енергійний)": "Speaker_18",
    "Speaker_0 (спокійний, дикторський)": "Speaker_0",
    "Speaker_11 (дуже глибокий бас)": "Speaker_11",
    "Speaker_24 (басовий)": "Speaker_24",
    "Speaker_36 (низький)": "Speaker_36",
    "Speaker_53 (низький, рівний)": "Speaker_53",
    "Speaker_1 (класичний)": "Speaker_1",
    "Speaker_56 (класичний)": "Speaker_56",
    "Speaker_16 (середній)": "Speaker_16",
    "Speaker_21 (середній)": "Speaker_21",
    "Speaker_34 (середній)": "Speaker_34",
    "Speaker_69 (середній)": "Speaker_69",
    "Speaker_29 (легший чоловічий)": "Speaker_29",
    "Speaker_35 (вищий чоловічий)": "Speaker_35",
}

HOLOS_FEMALE_VOICES: dict[str, str] = {
    "Speaker_43 (теплий, природний)": "Speaker_43",
    "Speaker_30 (глибший, зрілий жіночий)": "Speaker_30",
    "Speaker_37 (дзвінкий, молодий)": "Speaker_37",
    "Гаська Шиян (живий, авторський)": "Гаська Шиян",
    "Speaker_17 (м'який)": "Speaker_17",
    "Speaker_67 (середній)": "Speaker_67",
    "Speaker_78 (середній)": "Speaker_78",
    "Speaker_12 (середній)": "Speaker_12",
    "Speaker_26 (світлий)": "Speaker_26",
    "Speaker_3 (світлий)": "Speaker_3",
    "Speaker_59 (високий)": "Speaker_59",
}

EDGE_VOICES = {
    "male": "uk-UA-OstapNeural",
    "female": "uk-UA-PolinaNeural",
}

GEMINI_TTS_VOICES = {
    "male_1": "Charon",
    "male_2": "Puck",
    "female_1": "Aoede",
    "female_2": "Kore",
    "male": "Charon",
    "female": "Aoede",
}

OPENAI_TTS_VOICES = {
    "male_1": "onyx",
    "male_2": "echo",
    "female_1": "nova",
    "female_2": "shimmer",
    "male": "onyx",
    "female": "nova",
}

ELEVENLABS_TTS_VOICES = {
    "male_1": "JBFqnCBsd6RMkjVDRZzb",  # George (premade)
    "male_2": "IKne3meq5aSn9XLyUdCD",  # Charlie (premade)
    "female_1": "EXAVITQu4vr4xnSDxMaL",  # Sarah (premade)
    "female_2": "FGY2WhTYpPnrIDTdsKH5",  # Laura (premade)
    "male": "JBFqnCBsd6RMkjVDRZzb",
    "female": "EXAVITQu4vr4xnSDxMaL",
}

AZURE_TTS_VOICES: dict[str, tuple[str, str]] = {
    "male_1": ("uk-UA-OstapNeural", "+0%"),
    "male_2": ("uk-UA-OstapNeural", "-8%"),
    "female_1": ("uk-UA-PolinaNeural", "+0%"),
    "female_2": ("uk-UA-PolinaNeural", "-8%"),
    "male": ("uk-UA-OstapNeural", "+0%"),
    "female": ("uk-UA-PolinaNeural", "+0%"),
}

GCLOUD_TTS_VOICES: dict[str, tuple[str, float]] = {
    "male_1": ("uk-UA-Wavenet-A", -4.0),
    "male_2": ("uk-UA-Wavenet-A", -2.0),
    "female_1": ("uk-UA-Wavenet-A", 0.0),
    "female_2": ("uk-UA-Wavenet-A", -1.5),
    "male": ("uk-UA-Wavenet-A", -4.0),
    "female": ("uk-UA-Wavenet-A", 0.0),
}


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    translated_text: str = ""
    gender: Literal["male", "female"] = "male"
    role: Literal["male_1", "male_2", "female_1", "female_2"] = "male_1"
    audio_path: Path | None = None

    @property
    def duration(self) -> float:
        return max(0.05, self.end - self.start)


@dataclass
class DubbingConfig:
    gemini_api_key: str = ""
    asr_backend: Literal["local_whisper", "openai_compatible_asr"] = "local_whisper"
    asr_api_url: str = "https://api.groq.com/openai/v1"
    asr_api_key: str = ""
    asr_api_model: str = "whisper-large-v3-turbo"
    translation_backend: Literal[
        "local_lmstudio",
        "local_nllb_1.3b",
        "local_nllb_600m",
        "local_ollama",
        "gemini",
        "openai_compatible",
    ] = "local_lmstudio"
    lmstudio_url: str = "http://127.0.0.1:1234"
    lmstudio_model: str = ""
    ollama_model: str = "gemma3:12b"
    ollama_url: str = "http://127.0.0.1:11434"
    openai_api_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    tts_api_url: str = "https://api.openai.com/v1"
    tts_api_key: str = ""
    tts_api_model: str = "gpt-4o-mini-tts"
    source_language: str | None = None
    audio_stream_index: int | None = None
    whisper_model: str = "large-v3-turbo"
    gemini_model: str = "gemini-3.5-flash-lite"
    dubbing_mode: Literal["voiceover", "demucs"] = "voiceover"
    voice_mode: Literal[
        "holos_auto_clone",
        "holos_auto",
        "holos_male",
        "holos_female",
        "holos_clone",
        "edge_auto",
        "edge_male",
        "edge_female",
        "gemini_tts",
        "azure_tts",
        "gcloud_tts",
        "openai_tts",
        "elevenlabs_tts",
    ] = "holos_auto_clone"
    holos_male_voice: str = "Speaker_42"
    holos_male2_voice: str = "Speaker_18"
    holos_female_voice: str = "Speaker_43"
    holos_female2_voice: str = "Speaker_30"
    holos_clone_audio: str | None = None
    clone_skip_seconds: float = 15.0
    ducking_volume: float = 0.18
    voice_gain: float = 1.10
    max_speedup: float = 1.28
    output_format: Literal["mp4", "mkv"] = "mp4"
    keep_original_track: bool = True
    save_subtitles: bool = True
    glossary: str = ""
    preview_seconds: int = 0


@dataclass
class DubbingResult:
    output_video: Path
    output_dir: Path
    detected_language: str
    mixed_audio_path: Path | None = None
    segments: list[Segment] = field(default_factory=list)
    srt_uk_path: Path | None = None
    srt_orig_path: Path | None = None
    elapsed_seconds: float = 0.0
