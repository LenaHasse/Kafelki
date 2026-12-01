@echo off
setlocal DisableDelayedExpansion

rem The .venv may sit in backend\ or one level up in the repository root.
set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=%~dp0..\.venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Brak srodowiska .venv w backend\ ani w katalogu glownym. Utworz je wedlug instrukcji Windows w README.md. >&2
    exit /b 1
)

set "PATH=%VENV%\Scripts;%PATH%"
if not defined HF_HOME if exist "%VENV%\huggingface" set "HF_HOME=%VENV%\huggingface"

"%VENV%\Scripts\python.exe" "%~dp0detect_vehicles.py" --output-dir "%~dp0wyniki" %*
exit /b %ERRORLEVEL%
