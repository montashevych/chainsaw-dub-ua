@echo off
cd /d "%~dp0"

set "HF_HOME=%~dp0.cache\huggingface"
set "HUGGINGFACE_HUB_CACHE=%~dp0.cache\huggingface\hub"
set "TORCH_HOME=%~dp0.cache\torch"
set "STANZA_RESOURCES_DIR=%~dp0.cache\stanza_resources"
set "GRADIO_TEMP_DIR=%~dp0.cache\gradio_tmp"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%~dp0.cache\tmp"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

echo Running Chainsaw Dub UA verification in %~dp0 ...
".venv\Scripts\python.exe" -u "scripts\verify_setup.py"
echo.
echo Done!
pause
