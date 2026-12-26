@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found!
    pause
    exit /b 1
)

if not exist "%~dp0.cache\huggingface" mkdir "%~dp0.cache\huggingface"
if not exist "%~dp0.cache\torch" mkdir "%~dp0.cache\torch"
if not exist "%~dp0.cache\stanza_resources" mkdir "%~dp0.cache\stanza_resources"
if not exist "%~dp0.cache\gradio_tmp" mkdir "%~dp0.cache\gradio_tmp"
if not exist "%~dp0.cache\tmp" mkdir "%~dp0.cache\tmp"

set "HF_HOME=%~dp0.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%~dp0.cache\huggingface\hub"
set "TORCH_HOME=%~dp0.cache\torch"
set "STANZA_RESOURCES_DIR=%~dp0.cache\stanza_resources"
set "GRADIO_TEMP_DIR=%~dp0.cache\gradio_tmp"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "GRADIO_ANALYTICS_ENABLED=False"

echo Starting VideoDub UA Studio...
echo Cache dir: %~dp0.cache
".venv\Scripts\python.exe" -u app.py
pause
