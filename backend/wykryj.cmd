@echo off
setlocal DisableDelayedExpansion

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Brak srodowiska .venv. Utworz je wedlug instrukcji Windows w README.md. >&2
    exit /b 1
)

set "PATH=%~dp0.venv\Scripts;%PATH%"
if not defined HF_HOME if exist "%~dp0.venv\huggingface" set "HF_HOME=%~dp0.venv\huggingface"

"%~dp0.venv\Scripts\python.exe" "%~dp0detect_vehicles.py" --output-dir "%~dp0wyniki" %*
exit /b %ERRORLEVEL%
