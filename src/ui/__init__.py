from __future__ import annotations

import os

import gradio as gr

from src.config import OUTPUTS_ROOT
from src.translators import list_lmstudio_models, list_ollama_models
from src.ui.handlers import (
    _apply_preset_cinema_clone,
    _apply_preset_voiceover_studio,
    _clean_old_caches,
    _get_history_rows,
    _job_choices,
    _on_dubbing_mode_change,
    _open_path_in_os,
    _preview_cloned_voice,
    _preview_female_voice,
    _preview_male_voice,
    _refresh_lmstudio_models,
    _refresh_ollama_models,
    _save_api_key,
    _test_api_key,
    _toggle_asr_panel,
    _toggle_provider_panels,
    inspect_uploaded_video,
    load_job_into_editor,
    process_video_stream,
    run_redub_from_editor,
)
from src.ui.styles import CUSTOM_CSS, _get_header_html, _get_system_info_md, _render_progress_html
from src.ui.tabs.editor_tab import build_editor_tab
from src.ui.tabs.history_tab import build_history_tab
from src.ui.tabs.studio_tab import build_studio_tab


def build_ui() -> gr.Blocks:
    """Assemble the 3-tab VideoDub UA Studio interface and wire all Gradio events."""
    print("[2/4] Checking LM Studio and Ollama...", flush=True)
    saved_key = os.environ.get("GEMINI_API_KEY", "")
    saved_openai_key = os.environ.get("OPENAI_API_KEY", "")
    saved_tts_key = os.environ.get("TTS_API_KEY", "")
    saved_asr_key = os.environ.get("ASR_API_KEY", "")
    lms_initial_models = list_lmstudio_models("http://127.0.0.1:1234")
    ollama_installed = list_ollama_models()
    print(f"      LM Studio models: {lms_initial_models}", flush=True)
    print("[3/4] Building Studio UI & checking GPU...", flush=True)

    with gr.Blocks(title="VideoDub UA Studio") as demo:
        header_html = gr.HTML(_get_header_html())
        last_job_dir_state = gr.State("")
        last_video_path_state = gr.State("")

        with gr.Tabs():
            s = build_studio_tab(
                saved_key=saved_key,
                saved_openai_key=saved_openai_key,
                saved_tts_key=saved_tts_key,
                saved_asr_key=saved_asr_key,
                lms_initial_models=lms_initial_models,
                ollama_installed=ollama_installed,
            )
            e = build_editor_tab()
            h = build_history_tab()

        # ==================== EVENT WIRING ====================
        s["video_input"].change(
            fn=inspect_uploaded_video,
            inputs=[s["video_input"], s["local_path_input"]],
            outputs=[s["media_info_md"], s["audio_track"]],
        )
        s["local_path_input"].change(
            fn=inspect_uploaded_video,
            inputs=[s["video_input"], s["local_path_input"]],
            outputs=[s["media_info_md"], s["audio_track"]],
        )

        provider_outputs = [
            s["lmstudio_panel"],
            s["gemini_panel"],
            s["ollama_panel"],
            s["openai_llm_panel"],
            s["cloud_tts_panel"],
            s["auto_clone_panel"],
            s["holos_studio_panel"],
            s["holos_clone_panel"],
        ]
        s["translation_backend"].change(
            fn=_toggle_provider_panels,
            inputs=[s["translation_backend"], s["voice_mode"]],
            outputs=provider_outputs,
        )
        s["voice_mode"].change(
            fn=_toggle_provider_panels,
            inputs=[s["translation_backend"], s["voice_mode"]],
            outputs=provider_outputs,
        )
        s["asr_backend_dd"].change(
            fn=_toggle_asr_panel,
            inputs=[s["asr_backend_dd"]],
            outputs=[s["local_asr_panel"], s["cloud_asr_panel"]],
        )
        s["dubbing_mode"].change(
            fn=_on_dubbing_mode_change,
            inputs=[s["dubbing_mode"]],
            outputs=[s["ducking_percent"]],
        )
        e["ed_dubbing_mode"].change(
            fn=_on_dubbing_mode_change,
            inputs=[e["ed_dubbing_mode"]],
            outputs=[e["ed_ducking"]],
        )

        s["preview_male_btn"].click(fn=_preview_male_voice, inputs=[s["holos_male_dd"]], outputs=[s["holos_preview_audio"]])
        s["preview_male2_btn"].click(fn=_preview_male_voice, inputs=[s["holos_male2_dd"]], outputs=[s["holos_preview_audio"]])
        s["preview_female_btn"].click(fn=_preview_female_voice, inputs=[s["holos_female_dd"]], outputs=[s["holos_preview_audio"]])
        s["preview_female2_btn"].click(fn=_preview_female_voice, inputs=[s["holos_female2_dd"]], outputs=[s["holos_preview_audio"]])
        s["preview_clone_btn"].click(fn=_preview_cloned_voice, inputs=[s["holos_clone_audio"]], outputs=[s["holos_preview_audio"]])

        s["refresh_lmstudio_btn"].click(
            fn=_refresh_lmstudio_models,
            inputs=[s["lmstudio_url_input"]],
            outputs=[s["lmstudio_model_dd"], s["lmstudio_status_md"]],
        )
        s["refresh_ollama_btn"].click(
            fn=_refresh_ollama_models,
            outputs=[s["ollama_model_dd"], s["ollama_status_md"]],
        )
        s["save_key_btn"].click(fn=_save_api_key, inputs=[s["api_key_input"]], outputs=[s["key_status_md"], header_html])
        s["test_key_btn"].click(fn=_test_api_key, inputs=[s["api_key_input"], s["gemini_model"]], outputs=[s["key_status_md"]])

        preset_outputs = [
            s["dubbing_mode"],
            s["voice_mode"],
            s["whisper_model"],
            s["voice_volume_percent"],
            s["ducking_percent"],
            s["output_format"],
            s["preset_status"],
        ]
        s["preset_cinema_btn"].click(fn=_apply_preset_cinema_clone, outputs=preset_outputs)
        s["preset_vo_btn"].click(fn=_apply_preset_voiceover_studio, outputs=preset_outputs)

        run_event = s["run_btn"].click(
            fn=process_video_stream,
            inputs=[
                s["video_input"],
                s["local_path_input"],
                s["preview_duration_radio"],
                s["translation_backend"],
                s["lmstudio_url_input"],
                s["lmstudio_model_dd"],
                s["api_key_input"],
                s["save_key_chk"],
                s["ollama_model_dd"],
                s["openai_url_input"],
                s["openai_key_input"],
                s["openai_model_input"],
                s["source_lang"],
                s["audio_track"],
                s["dubbing_mode"],
                s["voice_mode"],
                s["tts_url_input"],
                s["tts_key_input"],
                s["tts_model_input"],
                s["clone_skip_seconds"],
                s["holos_male_dd"],
                s["holos_male2_dd"],
                s["holos_female_dd"],
                s["holos_female2_dd"],
                s["holos_clone_audio"],
                s["voice_volume_percent"],
                s["ducking_percent"],
                s["asr_backend_dd"],
                s["whisper_model"],
                s["asr_url_input"],
                s["asr_key_input"],
                s["asr_model_input"],
                s["gemini_model"],
                s["max_speedup"],
                s["output_format"],
                s["keep_original"],
                s["save_subs"],
                s["glossary"],
            ],
            outputs=[
                s["status_html"],
                s["video_output"],
                s["audio_output"],
                s["run_stats_md"],
                s["files_output"],
                s["log_output"],
                s["transcript_preview"],
                last_job_dir_state,
                last_video_path_state,
                e["editor_job_dd"],
                e["editor_table"],
                h["history_table"],
                h["system_info_md"],
            ],
            show_progress="hidden",
        )
        s["cancel_btn"].click(fn=None, cancels=[run_event])

        s["open_video_btn"].click(
            fn=lambda p: _open_path_in_os(p),
            inputs=[last_video_path_state],
            outputs=[s["open_dir_msg"]],
        )
        s["open_result_dir_btn"].click(
            fn=lambda p: _open_path_in_os(p),
            inputs=[last_job_dir_state],
            outputs=[s["open_dir_msg"]],
        )

        # Tab 2 events
        e["refresh_jobs_btn"].click(
            fn=lambda: gr.update(choices=_job_choices(), value=_job_choices()[0] if _job_choices() else None),
            outputs=[e["editor_job_dd"]],
        )
        e["load_job_btn"].click(
            fn=load_job_into_editor,
            inputs=[e["editor_job_dd"]],
            outputs=[e["editor_info_md"], e["editor_table"]],
        )
        e["redub_btn"].click(
            fn=run_redub_from_editor,
            inputs=[
                e["editor_job_dd"],
                e["editor_table"],
                e["ed_voice_mode"],
                e["ed_clone_skip"],
                s["holos_male_dd"],
                s["holos_male2_dd"],
                s["holos_female_dd"],
                s["holos_female2_dd"],
                s["holos_clone_audio"],
                e["ed_dubbing_mode"],
                e["ed_voice_vol"],
                e["ed_ducking"],
                e["ed_speedup"],
                e["ed_output_fmt"],
                e["ed_keep_orig"],
                s["api_key_input"],
                s["tts_url_input"],
                s["tts_key_input"],
                s["tts_model_input"],
            ],
            outputs=[
                e["redub_status_md"],
                e["ed_video_out"],
                e["ed_audio_out"],
                e["ed_files_out"],
                e["ed_log_out"],
                h["history_table"],
            ],
            show_progress_on=[e["redub_status_md"]],
        )

        # Tab 3 events
        h["refresh_hist_btn"].click(
            fn=lambda: (_get_history_rows(), _get_system_info_md()),
            outputs=[h["history_table"], h["system_info_md"]],
        )
        h["open_outputs_btn"].click(
            fn=lambda: _open_path_in_os(OUTPUTS_ROOT),
            outputs=[h["sys_action_msg"]],
        )
        h["clean_cache_btn"].click(
            fn=_clean_old_caches,
            outputs=[h["sys_action_msg"], h["system_info_md"]],
        )

    return demo


__all__ = [
    "CUSTOM_CSS",
    "_render_progress_html",
    "_toggle_asr_panel",
    "_toggle_provider_panels",
    "build_ui",
]
