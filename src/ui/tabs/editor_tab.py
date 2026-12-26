from __future__ import annotations

import gradio as gr

from src.models import DUBBING_MODES, VOICE_MODES
from src.ui.handlers import _job_choices


def build_editor_tab() -> dict:
    """Build Tab 2: transcript editor and instant re-dubbing from cached audio stems."""
    with gr.Tab("Редактор і швидка переозвучка"):
        gr.Markdown(
            "Тут можна виправити текст, поставити ручний наголос `+` (напр. `Му+дрого`), "
            "**підкрутити гучність озвучки/фону** або перемкнути між **авто-клонуванням акторів** і **студійними голосами HolosTTS** "
            "та перезібрати відео за секунди (без повторного Whisper і LLM)."
        )
        with gr.Row():
            editor_job_dd = gr.Dropdown(
                label="Збережений проєкт",
                choices=_job_choices(),
                value=_job_choices()[0] if _job_choices() else None,
                scale=4,
            )
            refresh_jobs_btn = gr.Button("Оновити", scale=1)
            load_job_btn = gr.Button("Завантажити", variant="secondary", scale=1)

        editor_info_md = gr.Markdown("")

        editor_table = gr.Dataframe(
            headers=["#", "Таймкод", "Голос", "Оригінал", "Переклад (UK)"],
            datatype=["number", "str", "str", "str", "str"],
            label="Редагуйте колонки «Голос» (Чол. 1 / Чол. 2 / Жін. 1 / Жін. 2) та «Переклад (UK)»",
            wrap=True,
            interactive=True,
        )

        with gr.Row():
            ed_voice_mode = gr.Dropdown(
                label="Режим озвучки",
                choices=list(VOICE_MODES.keys()),
                value=list(VOICE_MODES.keys())[0],
            )
            ed_dubbing_mode = gr.Dropdown(
                label="Зведення фону (кеш Demucs підхоплюється миттєво)",
                choices=list(DUBBING_MODES.keys()),
                value=list(DUBBING_MODES.keys())[0],
            )
            ed_output_fmt = gr.Radio(label="Формат", choices=["mp4", "mkv"], value="mp4")

        with gr.Row():
            ed_voice_vol = gr.Slider(
                label="Гучність української озвучки (%)",
                minimum=50,
                maximum=200,
                step=5,
                value=110,
            )
            ed_ducking = gr.Slider(
                label="Гучність фону / оригіналу (%)",
                minimum=0,
                maximum=100,
                step=2,
                value=18,
            )
            ed_clone_skip = gr.Slider(
                label="Пропустити перші N с (не озвучувати заставку)",
                minimum=0,
                maximum=300,
                step=5,
                value=15,
            )
            ed_speedup = gr.Slider(label="Макс. прискорення", minimum=1.0, maximum=1.5, step=0.02, value=1.28)
            ed_keep_orig = gr.Checkbox(label="Залишити оригінал 2-ю доріжкою", value=True)

        redub_btn = gr.Button("Переозвучити й перезібрати відео", variant="primary", size="lg")
        redub_status_md = gr.Markdown("")

        with gr.Row():
            ed_video_out = gr.Video(label="Оновлене відео (MP4)")
            with gr.Column():
                ed_audio_out = gr.Audio(label="Оновлена аудіодоріжка (MKV)", type="filepath", visible=False)
                ed_files_out = gr.File(label="Оновлені файли")
                ed_log_out = gr.Textbox(label="Лог переозвучки", lines=6, interactive=False, elem_classes=["mono-log"])

    return {
        "editor_job_dd": editor_job_dd,
        "refresh_jobs_btn": refresh_jobs_btn,
        "load_job_btn": load_job_btn,
        "editor_info_md": editor_info_md,
        "editor_table": editor_table,
        "ed_voice_mode": ed_voice_mode,
        "ed_dubbing_mode": ed_dubbing_mode,
        "ed_output_fmt": ed_output_fmt,
        "ed_voice_vol": ed_voice_vol,
        "ed_ducking": ed_ducking,
        "ed_clone_skip": ed_clone_skip,
        "ed_speedup": ed_speedup,
        "ed_keep_orig": ed_keep_orig,
        "redub_btn": redub_btn,
        "redub_status_md": redub_status_md,
        "ed_video_out": ed_video_out,
        "ed_audio_out": ed_audio_out,
        "ed_files_out": ed_files_out,
        "ed_log_out": ed_log_out,
    }
