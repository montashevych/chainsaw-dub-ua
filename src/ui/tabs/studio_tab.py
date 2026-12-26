from __future__ import annotations

import gradio as gr

from src.models import (
    ASR_BACKENDS,
    DUBBING_MODES,
    GEMINI_MODELS,
    HOLOS_FEMALE_VOICES,
    HOLOS_MALE_VOICES,
    SOURCE_LANGUAGES,
    TRANSLATION_BACKENDS,
    VOICE_MODES,
    WHISPER_MODELS,
)
from src.ui.handlers import AUTO_LMSTUDIO_MODEL, AUTO_TRACK_LABEL, PREVIEW_DURATION_OPTIONS
from src.ui.styles import _render_progress_html


def build_studio_tab(
    *,
    saved_key: str,
    saved_openai_key: str,
    saved_tts_key: str,
    saved_asr_key: str,
    lms_initial_models: list[str],
    ollama_installed: list[str],
) -> dict:
    """Build Tab 1: main translation and dubbing studio."""
    with gr.Tab("Студія перекладу"):
        with gr.Row():
            preset_cinema_btn = gr.Button(
                "Пресет: Кіно / Аніме (Клонування голосів + Demucs + large-v3)",
                size="sm",
            )
            preset_vo_btn = gr.Button(
                "Пресет: Швидкий закадровий (Студійні голоси HolosTTS)",
                size="sm",
            )
        preset_status = gr.Markdown("")

        with gr.Row():
            # ==================== LEFT COLUMN: 3-STEP CONTROLS ====================
            with gr.Column(scale=5):
                # --- STEP 1: VIDEO & CLIP LENGTH ---
                with gr.Group(elem_classes=["step-card"]):
                    gr.Markdown("1. Відео та тривалість", elem_classes=["step-title"])
                    local_path_input = gr.Textbox(
                        label="Шлях до файлу на диску (рекомендовано для великих фільмів — без копіювання)",
                        placeholder='ПКМ по файлу у Windows → «Копіювати як шлях» і вставте сюди (Ctrl+V)',
                    )
                    with gr.Accordion("Або перетягніть невелике відео сюди (Drag & Drop)", open=False):
                        video_input = gr.File(
                            label="Відеофайл (.mp4, .mkv, .mov, .webm, .avi)",
                            file_types=["video"],
                            type="filepath",
                        )
                    media_info_md = gr.Markdown(
                        "Вставте шлях до фільму або перетягніть відеофайл — одразу покажу параметри й аудіодоріжки.",
                        elem_classes=["info-callout"],
                    )
                    preview_duration_radio = gr.Radio(
                        label="Скільки обробити (для швидкої проби оберіть 120 с або 180 с)",
                        choices=list(PREVIEW_DURATION_OPTIONS.keys()),
                        value="180 с",
                    )

                # --- STEP 2: LANGUAGE & TRANSLATION ---
                with gr.Group(elem_classes=["step-card"]):
                    gr.Markdown("2. Мова та переклад", elem_classes=["step-title"])
                    with gr.Row():
                        source_lang = gr.Dropdown(
                            label="Мова оригіналу (вказуйте явно для фільмів!)",
                            choices=list(SOURCE_LANGUAGES.keys()),
                            value="Автовизначення",
                        )
                        audio_track = gr.Dropdown(
                            label="Аудіодоріжка у файлі",
                            choices=[AUTO_TRACK_LABEL],
                            value=AUTO_TRACK_LABEL,
                            interactive=True,
                        )

                    translation_backend = gr.Dropdown(
                        label="Двигун перекладу",
                        choices=list(TRANSLATION_BACKENDS.keys()),
                        value=list(TRANSLATION_BACKENDS.keys())[0],
                    )

                    with gr.Group(visible=True) as lmstudio_panel:
                        with gr.Row():
                            lmstudio_model_dd = gr.Dropdown(
                                label="Модель у LM Studio",
                                choices=[AUTO_LMSTUDIO_MODEL] + lms_initial_models,
                                value=(lms_initial_models[0] if lms_initial_models else AUTO_LMSTUDIO_MODEL),
                                allow_custom_value=True,
                                scale=3,
                            )
                            lmstudio_url_input = gr.Textbox(
                                label="Сервер LM Studio",
                                value="http://127.0.0.1:1234",
                                scale=2,
                            )
                            refresh_lmstudio_btn = gr.Button("Оновити", size="sm", scale=1)
                        lmstudio_status_md = gr.Markdown("")

                    with gr.Group(visible=False) as gemini_panel:
                        with gr.Row():
                            api_key_input = gr.Textbox(
                                label="Gemini API-ключ (Google AI Studio)",
                                value=saved_key,
                                placeholder="AIza... або AQ.A...",
                                type="password",
                                scale=4,
                            )
                            save_key_chk = gr.Checkbox(label="Зберегти", value=True, scale=1)
                        with gr.Row():
                            gemini_model = gr.Dropdown(
                                label="Модель Gemini",
                                choices=GEMINI_MODELS,
                                value=GEMINI_MODELS[0],
                                allow_custom_value=True,
                                scale=2,
                            )
                            save_key_btn = gr.Button("Зберегти ключ", size="sm", scale=1)
                            test_key_btn = gr.Button("Перевірити", size="sm", scale=1)
                        key_status_md = gr.Markdown("")

                    with gr.Group(visible=False) as ollama_panel:
                        with gr.Row():
                            ollama_model_dd = gr.Dropdown(
                                label="Локальна модель Ollama",
                                choices=ollama_installed or ["gemma3:12b", "qwen2.5:14b", "qwen3:8b"],
                                value=(ollama_installed[0] if ollama_installed else "gemma3:12b"),
                                allow_custom_value=True,
                                scale=3,
                            )
                            refresh_ollama_btn = gr.Button("Оновити", size="sm", scale=1)
                        ollama_status_md = gr.Markdown("")

                    with gr.Group(visible=False) as openai_llm_panel:
                        openai_url_input = gr.Dropdown(
                            label="Base URL (OpenAI / OpenRouter / DeepSeek / Groq)",
                            choices=[
                                "https://api.openai.com/v1",
                                "https://openrouter.ai/api/v1",
                                "https://api.deepseek.com/v1",
                                "https://api.groq.com/openai/v1",
                            ],
                            value="https://api.openai.com/v1",
                            allow_custom_value=True,
                        )
                        with gr.Row():
                            openai_key_input = gr.Textbox(
                                label="API-ключ перекладу",
                                value=saved_openai_key,
                                placeholder="sk-... / sk-or-... / gsk_...",
                                type="password",
                                scale=3,
                            )
                            openai_model_input = gr.Textbox(
                                label="Модель",
                                value="gpt-4o-mini",
                                placeholder="gpt-4o-mini / deepseek-chat / ...",
                                scale=2,
                            )

                # --- STEP 3: VOICE, CLONING & VOLUME ---
                with gr.Group(elem_classes=["step-card"]):
                    gr.Markdown("3. Голос, клонування і гучність", elem_classes=["step-title"])
                    voice_mode = gr.Dropdown(
                        label="Режим озвучки (вибір між копіюванням голосів акторів і студійними HolosTTS)",
                        choices=list(VOICE_MODES.keys()),
                        value=list(VOICE_MODES.keys())[0],
                    )

                    with gr.Group(visible=False) as cloud_tts_panel:
                        with gr.Row():
                            tts_key_input = gr.Textbox(
                                label="TTS API-ключ (OpenAI або ElevenLabs)",
                                value=saved_tts_key,
                                placeholder="sk-... або ElevenLabs API key",
                                type="password",
                                scale=3,
                            )
                            tts_model_input = gr.Textbox(
                                label="TTS модель",
                                value="gpt-4o-mini-tts",
                                placeholder="gpt-4o-mini-tts / tts-1 / eleven_multilingual_v2",
                                scale=2,
                            )
                        tts_url_input = gr.Textbox(
                            label="TTS Base URL (для OpenAI-сумісного TTS; для ElevenLabs ігнорується)",
                            value="https://api.openai.com/v1",
                        )

                    clone_skip_seconds = gr.Slider(
                        label="Пропустити перші N секунд (не перекладати, не озвучувати і не брати для клонування заставку)",
                        minimum=0,
                        maximum=300,
                        step=5,
                        value=15,
                    )

                    with gr.Group(visible=True) as auto_clone_panel:
                        auto_clone_tip = gr.Markdown(
                            "**Авто-клонування 2 голосів:** програма через Demucs виділить чисті голоси, "
                            "зніме **2 фіксовані тембри (1 чоловічий + 1 жіночий)** із до 14 с мовлення і триматиме їх стабільно на весь фільм.",
                            elem_classes=["info-callout"],
                        )

                    with gr.Group(visible=False) as holos_studio_panel:
                        gr.Markdown(
                            "4 голоси персонажів (використовуються для **HolosTTS** та як чисті українські еталони для **Fish Speech 1.5 UA**):",
                            elem_classes=["info-callout"],
                        )
                        with gr.Row():
                            holos_male_dd = gr.Dropdown(
                                label="Чол. 1 — основний / старший",
                                choices=list(HOLOS_MALE_VOICES.keys()),
                                value=list(HOLOS_MALE_VOICES.keys())[0],
                                scale=3,
                            )
                            preview_male_btn = gr.Button("Прослухати", size="sm", scale=1)
                        with gr.Row():
                            holos_male2_dd = gr.Dropdown(
                                label="Чол. 2 — інший / молодший",
                                choices=list(HOLOS_MALE_VOICES.keys()),
                                value=list(HOLOS_MALE_VOICES.keys())[2],
                                scale=3,
                            )
                            preview_male2_btn = gr.Button("Прослухати", size="sm", scale=1)
                        with gr.Row():
                            holos_female_dd = gr.Dropdown(
                                label="Жін. 1 — основний / молодший",
                                choices=list(HOLOS_FEMALE_VOICES.keys()),
                                value=list(HOLOS_FEMALE_VOICES.keys())[0],
                                scale=3,
                            )
                            preview_female_btn = gr.Button("Прослухати", size="sm", scale=1)
                        with gr.Row():
                            holos_female2_dd = gr.Dropdown(
                                label="Жін. 2 — старший / бабця",
                                choices=list(HOLOS_FEMALE_VOICES.keys()),
                                value=list(HOLOS_FEMALE_VOICES.keys())[1],
                                scale=3,
                            )
                            preview_female2_btn = gr.Button("Прослухати", size="sm", scale=1)

                    with gr.Group(visible=False) as holos_clone_panel:
                        with gr.Row():
                            holos_clone_audio = gr.Audio(
                                label="Ваш аудіозразок для клонування (5–15 с чистого мовлення)",
                                type="filepath",
                                scale=3,
                            )
                            preview_clone_btn = gr.Button("Прослухати клон", size="sm", scale=1)

                    holos_preview_audio = gr.Audio(
                        label="Прослуховування голосу",
                        type="filepath",
                        autoplay=True,
                        visible=False,
                    )

                    dubbing_mode = gr.Dropdown(
                        label="Зведення фону (закадровий чи видалення оригінального голосу)",
                        choices=list(DUBBING_MODES.keys()),
                        value=list(DUBBING_MODES.keys())[0],
                    )

                    with gr.Row():
                        voice_volume_percent = gr.Slider(
                            label="Гучність української озвучки (%)",
                            minimum=50,
                            maximum=200,
                            step=5,
                            value=110,
                        )
                        ducking_percent = gr.Slider(
                            label="Гучність фону / оригіналу під час реплік (%)",
                            minimum=0,
                            maximum=100,
                            step=2,
                            value=18,
                        )

                # --- ADVANCED ACCORDION ---
                with gr.Accordion("Додаткові параметри (ASR/Whisper, словник імен, формат, темп)", open=False):
                    asr_backend_dd = gr.Dropdown(
                        label="Розпізнавання мовлення (ASR)",
                        choices=list(ASR_BACKENDS.keys()),
                        value=list(ASR_BACKENDS.keys())[0],
                    )
                    with gr.Group(visible=True) as local_asr_panel:
                        whisper_model = gr.Dropdown(
                            label="Модель Whisper (GPU)",
                            choices=list(WHISPER_MODELS.keys()),
                            value=list(WHISPER_MODELS.keys())[1],  # large-v3 cached & best for JA/KO/TH
                        )
                    with gr.Group(visible=False) as cloud_asr_panel:
                        asr_url_input = gr.Dropdown(
                            label="Whisper API Base URL (Groq / OpenAI)",
                            choices=[
                                "https://api.groq.com/openai/v1",
                                "https://api.openai.com/v1",
                            ],
                            value="https://api.groq.com/openai/v1",
                            allow_custom_value=True,
                        )
                        with gr.Row():
                            asr_key_input = gr.Textbox(
                                label="ASR API-ключ",
                                value=saved_asr_key,
                                placeholder="gsk_... або sk-...",
                                type="password",
                                scale=3,
                            )
                            asr_model_input = gr.Textbox(
                                label="Модель Whisper API",
                                value="whisper-large-v3-turbo",
                                scale=2,
                            )
                    glossary = gr.Textbox(
                        label="Словник імен і термінів",
                        placeholder="Nim = Нім\nMink = Мінк\nGojo = Ґоджо",
                        lines=2,
                    )
                    with gr.Row():
                        max_speedup = gr.Slider(
                            label="Макс. прискорення довгих реплік",
                            minimum=1.0,
                            maximum=1.5,
                            step=0.02,
                            value=1.28,
                        )
                        output_format = gr.Radio(
                            label="Формат відео",
                            choices=["mp4", "mkv"],
                            value="mp4",
                        )
                    with gr.Row():
                        keep_original = gr.Checkbox(
                            label="Залишити оригінал 2-ю аудіодоріжкою",
                            value=True,
                        )
                        save_subs = gr.Checkbox(
                            label="Зберегти субтитри (.srt)",
                            value=True,
                        )

                with gr.Row():
                    run_btn = gr.Button(
                        "Перекласти й озвучити відео",
                        variant="primary",
                        size="lg",
                        scale=3,
                    )
                    cancel_btn = gr.Button(
                        "Скасувати",
                        variant="stop",
                        size="lg",
                        scale=1,
                    )

            # ==================== RIGHT COLUMN: RESULT & MONITOR ====================
            with gr.Column(scale=5):
                status_html = gr.HTML(
                    value=_render_progress_html("idle", 0, ""),
                )

                video_output = gr.Video(
                    label="Готове відео (українська озвучка вже всередині!)",
                )
                audio_output = gr.Audio(
                    label="Прослуховування зведеної аудіодоріжки (для MKV)",
                    type="filepath",
                    visible=False,
                )

                with gr.Row():
                    open_video_btn = gr.Button("Відкрити відео у плеєрі", variant="secondary", size="sm")
                    open_result_dir_btn = gr.Button("Відкрити папку", size="sm")
                open_dir_msg = gr.Markdown("")

                log_output = gr.Textbox(
                    label="Що зараз відбувається (живий лог)",
                    lines=9,
                    interactive=False,
                    elem_classes=["mono-log"],
                )
                run_stats_md = gr.Markdown(
                    "*Інформація про поточну обробку та GPU з'явиться після запуску.*",
                    elem_classes=["run-stats-box"],
                )
                files_output = gr.File(label="Файли результату (відео та субтитри .srt)")

        transcript_preview = gr.Dataframe(
            headers=["#", "Таймкод", "Голос", "Оригінал", "Переклад (UK)"],
            datatype=["number", "str", "str", "str", "str"],
            label="Розпізнані та перекладені репліки (для швидкого редагування перейдіть на 2-гу вкладку)",
            wrap=True,
            interactive=False,
        )

    return {
        "preset_cinema_btn": preset_cinema_btn,
        "preset_vo_btn": preset_vo_btn,
        "preset_status": preset_status,
        "local_path_input": local_path_input,
        "video_input": video_input,
        "media_info_md": media_info_md,
        "preview_duration_radio": preview_duration_radio,
        "source_lang": source_lang,
        "audio_track": audio_track,
        "translation_backend": translation_backend,
        "lmstudio_panel": lmstudio_panel,
        "lmstudio_model_dd": lmstudio_model_dd,
        "lmstudio_url_input": lmstudio_url_input,
        "refresh_lmstudio_btn": refresh_lmstudio_btn,
        "lmstudio_status_md": lmstudio_status_md,
        "gemini_panel": gemini_panel,
        "api_key_input": api_key_input,
        "save_key_chk": save_key_chk,
        "gemini_model": gemini_model,
        "save_key_btn": save_key_btn,
        "test_key_btn": test_key_btn,
        "key_status_md": key_status_md,
        "ollama_panel": ollama_panel,
        "ollama_model_dd": ollama_model_dd,
        "refresh_ollama_btn": refresh_ollama_btn,
        "ollama_status_md": ollama_status_md,
        "openai_llm_panel": openai_llm_panel,
        "openai_url_input": openai_url_input,
        "openai_key_input": openai_key_input,
        "openai_model_input": openai_model_input,
        "voice_mode": voice_mode,
        "cloud_tts_panel": cloud_tts_panel,
        "tts_key_input": tts_key_input,
        "tts_model_input": tts_model_input,
        "tts_url_input": tts_url_input,
        "auto_clone_panel": auto_clone_panel,
        "clone_skip_seconds": clone_skip_seconds,
        "holos_studio_panel": holos_studio_panel,
        "holos_male_dd": holos_male_dd,
        "preview_male_btn": preview_male_btn,
        "holos_male2_dd": holos_male2_dd,
        "preview_male2_btn": preview_male2_btn,
        "holos_female_dd": holos_female_dd,
        "preview_female_btn": preview_female_btn,
        "holos_female2_dd": holos_female2_dd,
        "preview_female2_btn": preview_female2_btn,
        "holos_clone_panel": holos_clone_panel,
        "holos_clone_audio": holos_clone_audio,
        "preview_clone_btn": preview_clone_btn,
        "holos_preview_audio": holos_preview_audio,
        "dubbing_mode": dubbing_mode,
        "voice_volume_percent": voice_volume_percent,
        "ducking_percent": ducking_percent,
        "asr_backend_dd": asr_backend_dd,
        "local_asr_panel": local_asr_panel,
        "whisper_model": whisper_model,
        "cloud_asr_panel": cloud_asr_panel,
        "asr_url_input": asr_url_input,
        "asr_key_input": asr_key_input,
        "asr_model_input": asr_model_input,
        "glossary": glossary,
        "max_speedup": max_speedup,
        "output_format": output_format,
        "keep_original": keep_original,
        "save_subs": save_subs,
        "run_btn": run_btn,
        "cancel_btn": cancel_btn,
        "status_html": status_html,
        "video_output": video_output,
        "audio_output": audio_output,
        "open_video_btn": open_video_btn,
        "open_result_dir_btn": open_result_dir_btn,
        "open_dir_msg": open_dir_msg,
        "log_output": log_output,
        "run_stats_md": run_stats_md,
        "files_output": files_output,
        "transcript_preview": transcript_preview,
    }
