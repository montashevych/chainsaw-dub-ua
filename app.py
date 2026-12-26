from __future__ import annotations

from src.config import configure_runtime_env

configure_runtime_env()

print("[1/4] Loading Gradio...", flush=True)
import gradio as gr

from src.ui import (
    CUSTOM_CSS,
    _render_progress_html,
    _toggle_asr_panel,
    _toggle_provider_panels,
    build_ui,
)


def main() -> None:
    demo = build_ui()
    print("[4/4] Launching web server on http://127.0.0.1:7860 ...", flush=True)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
