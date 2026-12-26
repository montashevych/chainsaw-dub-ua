from __future__ import annotations

import gradio as gr

from src.ui.handlers import _get_history_rows
from src.ui.styles import _get_system_info_md


def build_history_tab() -> dict:
    """Build Tab 3: processed jobs history and local cache management."""
    with gr.Tab("Історія та система"):
        with gr.Row():
            refresh_hist_btn = gr.Button("Оновити історію", size="sm")
            open_outputs_btn = gr.Button("Відкрити папку outputs/", size="sm")
            clean_cache_btn = gr.Button("Очистити кеш переозвучки", variant="secondary", size="sm")
        sys_action_msg = gr.Markdown("")

        history_table = gr.Dataframe(
            headers=["Проєкт", "Мова", "Режим", "Реплік", "Оновлено", "Відеофайл"],
            value=_get_history_rows(),
            label="Оброблені відео",
            interactive=False,
        )

        system_info_md = gr.Markdown(_get_system_info_md())

    return {
        "refresh_hist_btn": refresh_hist_btn,
        "open_outputs_btn": open_outputs_btn,
        "clean_cache_btn": clean_cache_btn,
        "sys_action_msg": sys_action_msg,
        "history_table": history_table,
        "system_info_md": system_info_md,
    }
