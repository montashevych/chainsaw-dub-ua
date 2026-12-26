@echo off
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH!
    echo Please install Python 3.12 (x64) from https://www.python.org/downloads/
    echo and make sure "Add python.exe to PATH" is checked.
    pause
    exit /b 1
)

python --version

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment .venv already exists.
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
set "PIP_CACHE_DIR=%~dp0.cache\pip"

echo [2/3] Installing PyTorch + CUDA 12.8 ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [WARNING] PyTorch CUDA 12.8 install returned an error. Check your internet/GPU drivers.
)

echo [3/3] Installing project dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

echo.
echo Installation complete!
echo Run start.bat to launch VideoDub UA Studio.
pause
