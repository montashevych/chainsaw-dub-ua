from __future__ import annotations

import html
import os
from pathlib import Path

from src.config import LOCAL_CACHE_ROOT, OUTPUTS_ROOT
from src.models import Segment

AUTO_LMSTUDIO_MODEL = "Авто (найкраща завантажена LLM)"

PREVIEW_DURATION_OPTIONS: dict[str, int] = {
    "Увесь фільм": 0,
    "60 с": 60,
    "120 с": 120,
    "180 с": 180,
    "300 с": 300,
}

CUSTOM_CSS = """
.gradio-container {
    max-width: 1460px !important;
    margin: 0 auto !important;
}
.hero-card {
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.22), rgba(14, 165, 233, 0.12));
    border: 1px solid rgba(129, 140, 248, 0.32);
    border-radius: 16px;
    padding: 16px 22px;
    margin-bottom: 14px;
}
.hero-card h1 {
    margin: 0 0 4px 0 !important;
    font-size: 1.55rem !important;
    letter-spacing: -0.01em;
}
.hero-sub {
    opacity: 0.88;
    font-size: 0.92rem;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}
.badge-pill {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(129, 140, 248, 0.35);
}
.badge-ok {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(52, 211, 153, 0.42);
}
.step-card {
    background: rgba(148, 163, 184, 0.05) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    border-radius: 14px !important;
    padding: 14px 16px !important;
    margin-bottom: 12px !important;
}
.step-title {
    font-size: 1.02rem !important;
    font-weight: 700 !important;
    margin: 0 0 6px 0 !important;
    color: #a5b4fc !important;
}
.info-callout {
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.88rem;
}
.status-banner {
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(129, 140, 248, 0.30);
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 0.94rem;
    margin-bottom: 8px;
}
.mono-log textarea {
    font-family: "Cascadia Code", "Consolas", monospace !important;
    font-size: 0.82rem !important;
    line-height: 1.42 !important;
}
.prog-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.88), rgba(49, 46, 129, 0.42));
    border: 1px solid rgba(129, 140, 248, 0.38);
    border-radius: 14px;
    padding: 13px 16px;
    margin-bottom: 10px;
}
.prog-card.is-done {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.45), rgba(15, 23, 42, 0.82));
    border-color: rgba(52, 211, 153, 0.48);
}
.prog-card.is-error {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.45), rgba(15, 23, 42, 0.82));
    border-color: rgba(248, 113, 113, 0.48);
}
.prog-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    font-size: 0.93rem;
}
.prog-title {
    font-weight: 600;
    color: #e2e8f0;
}
.prog-meta {
    font-variant-numeric: tabular-nums;
    font-size: 0.84rem;
    color: #a5b4fc;
    white-space: nowrap;
}
.prog-card.is-done .prog-meta {
    color: #6ee7b7;
}
.prog-card.is-error .prog-meta {
    color: #fca5a5;
}
.prog-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.2);
    overflow: hidden;
    margin-bottom: 10px;
}
.prog-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366f1, #38bdf8);
    transition: width 0.28s ease;
}
.prog-card.is-done .prog-fill {
    background: linear-gradient(90deg, #10b981, #34d399);
}
.prog-card.is-error .prog-fill {
    background: linear-gradient(90deg, #ef4444, #f87171);
}
.prog-steps {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.prog-step {
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(148, 163, 184, 0.10);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #94a3b8;
}
.prog-step.active {
    background: rgba(99, 102, 241, 0.30);
    border-color: rgba(129, 140, 248, 0.65);
    color: #e0e7ff;
}
.prog-step.done {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(52, 211, 153, 0.45);
    color: #6ee7b7;
}
.run-stats-box {
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 0.86rem;
    margin-bottom: 8px;
}
"""


def _format_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} ГБ"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def _get_header_html() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            gpu_badge = f'<span class="badge-pill badge-ok">GPU: {name} · {vram_gb:.1f} ГБ VRAM · CUDA {torch.version.cuda}</span>'
        else:
            gpu_badge = '<span class="badge-pill">Режим CPU (GPU не знайдено)</span>'
    except Exception:
        gpu_badge = '<span class="badge-pill">PyTorch активний</span>'

    return f"""
    <div class="hero-card">
      <h1>VideoDub UA Studio</h1>
      <div class="hero-sub">Локальний AI-дубляж відео українською (Японська · Корейська · Тайська · Англійська → Українська) зі збереженням тембрів акторів і без втрати якості відео.</div>
      <div class="badge-row">
        {gpu_badge}
        <span class="badge-pill badge-ok">100% локально без API-ключа (LM Studio + HolosTTS + Whisper + Demucs)</span>
      </div>
    </div>
    """

def _list_saved_jobs() -> list[Path]:
    jobs = []
    if OUTPUTS_ROOT.exists():
        for entry in sorted(OUTPUTS_ROOT.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "job_meta.json").exists():
                jobs.append(entry)
    return jobs


def _get_system_info_md() -> str:
    hf_cache = Path(os.environ.get("HF_HOME", str(LOCAL_CACHE_ROOT / "huggingface")))
    torch_cache = Path(os.environ.get("TORCH_HOME", str(LOCAL_CACHE_ROOT / "torch")))
    out_size = _dir_size_bytes(OUTPUTS_ROOT)
    cache_total = sum(_dir_size_bytes(j / "_cache") for j in _list_saved_jobs())

    gpu_line = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_line = f"{props.name} ({props.total_memory / (1024**3):.1f} ГБ VRAM, CUDA {torch.version.cuda})"
    except Exception:
        pass

    return (
        f"### Локальне середовище\n"
        f"- **Відеокарта:** {gpu_line}\n"
        f"- **Папка результатів:** `{OUTPUTS_ROOT}` ({_format_size(out_size)}, кеш швидкої переозвучки: {_format_size(cache_total)})\n"
        f"- **Кеш моделей Whisper / HolosTTS / NLLB (`huggingface`):** {_format_size(_dir_size_bytes(hf_cache))}\n"
        f"- **Кеш моделей Demucs (`torch`):** {_format_size(_dir_size_bytes(torch_cache))}\n"
    )


def _get_vram_usage_str() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            used_gb = (total_b - free_b) / (1024**3)
            total_gb = total_b / (1024**3)
            return f"{used_gb:.1f} / {total_gb:.1f} ГБ"
    except Exception:
        pass
    return "N/A"


def _render_progress_html(state: str, pct: int, desc: str, elapsed_s: float = 0.0) -> str:
    pct = max(0, min(100, int(pct)))
    timer_str = _format_time(elapsed_s)
    safe_desc = html.escape(desc or "")

    if state == "idle":
        return (
            '<div class="prog-card">'
            '<div class="prog-top">'
            '<span class="prog-title">Готово до запуску</span>'
            '<span class="prog-meta">Очікування</span>'
            '</div>'
            '<div style="font-size:0.86rem;color:#cbd5e1;">'
            'Вставте шлях до відео, оберіть мову та натисніть «Перекласти й озвучити відео».'
            '</div>'
            '</div>'
        )

    steps = [
        (0, 15, "1. Аудіо"),
        (15, 40, "2. Whisper"),
        (40, 65, "3. Переклад"),
        (65, 88, "4. Озвучка"),
        (88, 95, "5. Мікс"),
        (95, 101, "6. Відео"),
    ]
    pills: list[str] = []
    for lo, hi, label in steps:
        if state == "done" or pct >= hi:
            cls = "prog-step done"
        elif lo <= pct < hi and state == "running":
            cls = "prog-step active"
        else:
            cls = "prog-step"
        pills.append(f'<span class="{cls}">{label}</span>')

    card_cls = "prog-card"
    if state == "done":
        card_cls += " is-done"
        meta = f"100% · За {timer_str}"
        bar_pct = 100
    elif state == "error":
        card_cls += " is-error"
        meta = f"Помилка · {timer_str}"
        bar_pct = max(4, pct)
    else:
        meta = f"{pct}% · Минуло: {timer_str}"
        bar_pct = pct

    return (
        f'<div class="{card_cls}">'
        f'<div class="prog-top">'
        f'<span class="prog-title">{safe_desc}</span>'
        f'<span class="prog-meta">{meta}</span>'
        f'</div>'
        f'<div class="prog-track"><div class="prog-fill" style="width:{bar_pct}%;"></div></div>'
        f'<div class="prog-steps">{"".join(pills)}</div>'
        f'</div>'
    )


def _render_run_stats_md(
    video_name: str,
    preview_label: str,
    backend_label: str,
    voice_label: str,
    elapsed_s: float,
    stage_desc: str,
    segments: list[Segment] | None = None,
    detected_lang: str | None = None,
) -> str:
    lines = [
        "**Інформація про поточну обробку**",
        f"- **Файл:** `{video_name}` · **Тривалість:** {preview_label}",
        f"- **Переклад:** {backend_label} · **Озвучка:** {voice_label}",
        f"- **Етап:** {stage_desc}",
        f"- **Минуло часу:** `{_format_time(elapsed_s)}` · **GPU VRAM:** `{_get_vram_usage_str()}`",
    ]
    if segments is not None:
        role_counts: dict[str, int] = {"male_1": 0, "male_2": 0, "female_1": 0, "female_2": 0}
        for s in segments:
            role_key = getattr(s, "role", "") or ("female_1" if getattr(s, "gender", "") == "female" else "male_1")
            if role_key in role_counts:
                role_counts[role_key] += 1
        lang_part = f"`{detected_lang}`" if detected_lang else "—"
        lines.append(
            f"- **Мова оригіналу:** {lang_part} · **Реплік:** `{len(segments)}` "
            f"(Чол. 1: {role_counts['male_1']}, Чол. 2: {role_counts['male_2']}, "
            f"Жін. 1: {role_counts['female_1']}, Жін. 2: {role_counts['female_2']})"
        )
    return "\n".join(lines)
