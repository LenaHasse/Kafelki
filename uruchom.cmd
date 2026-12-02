@echo off
setlocal DisableDelayedExpansion
rem Tryb do rozwijania frontendu: backend (Flask, port 8000) i Vite z przeladowaniem strony
rem po kazdej zmianie kodu. Do zwyklego uzycia: wykryj.cmd --app

set "ROOT=%~dp0"
set "VENV=%ROOT%backend\.venv"
if not exist "%VENV%\Scripts\python.exe" set "VENV=%ROOT%.venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Brak srodowiska .venv w backend\ ani w katalogu glownym. Utworz je wedlug README.md. >&2
    exit /b 1
)
set "PATH=%VENV%\Scripts;%PATH%"
if not defined HF_HOME if exist "%VENV%\huggingface" set "HF_HOME=%VENV%\huggingface"

where npm >nul 2>&1 || if exist "%ProgramFiles%\nodejs\npm.cmd" set "PATH=%ProgramFiles%\nodejs;%PATH%"
where npm >nul 2>&1 || (
    echo Brak Node.js. Zainstaluj go: winget install -e --id OpenJS.NodeJS.LTS >&2
    exit /b 1
)

"%VENV%\Scripts\python.exe" -c "import flask" >nul 2>&1 || (
    echo Instaluje zaleznosci backendu...
    "%VENV%\Scripts\python.exe" -m pip install -r "%ROOT%backend\requirements.txt" || exit /b 1
)
if not exist "%ROOT%frontend\node_modules" (
    echo Instaluje zaleznosci frontendu...
    pushd "%ROOT%frontend"
    call npm ci --no-audit --no-fund || (popd & exit /b 1)
    popd
)

start "Kafelki backend" /D "%ROOT%backend" "%VENV%\Scripts\python.exe" web_api.py
start "Kafelki frontend" /D "%ROOT%frontend" cmd /k npm run dev -- --open
echo Backend i frontend startuja w osobnych oknach. Zamknij te okna, zeby je zatrzymac.
