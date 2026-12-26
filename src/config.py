from __future__ import annotations

import gc
import os
import platform
from pathlib import Path

from dotenv import load_dotenv, set_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE_ROOT = PROJECT_ROOT / ".cache"
ENV_PATH = PROJECT_ROOT / ".env"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

_WMI_PATCHED = False


def configure_runtime_env() -> None:
    """Set local cache directories, disable Gradio telemetry, patch Windows WMI hang, and load .env."""
    global _WMI_PATCHED

    for sub in ("huggingface", "torch", "stanza_resources", "gradio_tmp", "tmp"):
        (LOCAL_CACHE_ROOT / sub).mkdir(parents=True, exist_ok=True)
    OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HOME", str(LOCAL_CACHE_ROOT / "huggingface"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(LOCAL_CACHE_ROOT / "huggingface" / "hub"))
    os.environ.setdefault("TORCH_HOME", str(LOCAL_CACHE_ROOT / "torch"))
    os.environ.setdefault("STANZA_RESOURCES_DIR", str(LOCAL_CACHE_ROOT / "stanza_resources"))
    os.environ.setdefault("GRADIO_TEMP_DIR", str(LOCAL_CACHE_ROOT / "gradio_tmp"))
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

    if os.name == "nt" and not _WMI_PATCHED:
        def _skip_wmi(*_args, **_kwargs):
            raise OSError("WMI bypassed")

        platform._wmi_query = _skip_wmi  # type: ignore[attr-defined]
        _WMI_PATCHED = True

    load_dotenv(ENV_PATH)


def save_env_secret(env_var: str, value: str) -> None:
    """Persist an API key locally into .env and mirror it in os.environ."""
    cleaned = (value or "").strip()
    if not cleaned:
        return
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")
    set_key(str(ENV_PATH), env_var, cleaned)
    os.environ[env_var] = cleaned


def clear_cuda_cache() -> None:
    """Release Python garbage and PyTorch CUDA cached blocks safely without importing torch eagerly."""
    gc.collect()
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
