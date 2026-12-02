#!/usr/bin/env bash
# Tryb dla osoby rozwijającej frontend: backend (Flask, port 8000) i Vite z przeładowaniem
# strony po każdej zmianie kodu (http://localhost:5173). Do zwykłego użycia: ./wykryj.sh --app
# Ctrl+C zatrzymuje oba.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

# The venv may be in backend/ or in the repository root; VENV overrides both.
VENV_DIR=""
for candidate in "${VENV:-}" "$ROOT/backend/.venv" "$ROOT/.venv"; do
    if [ -n "$candidate" ] && [ -x "$candidate/bin/python" ]; then
        VENV_DIR=$candidate
        break
    fi
done
if [ -z "$VENV_DIR" ]; then
    echo "Brak środowiska .venv. Utwórz je: python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt" >&2
    exit 1
fi
export PATH="$VENV_DIR/bin:$PATH"
if [ -z "${HF_HOME:-}" ] && [ -d "$VENV_DIR/huggingface" ]; then
    export HF_HOME="$VENV_DIR/huggingface"
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "Brak Node.js (npm). Zainstaluj Node.js 20 lub nowszy." >&2
    exit 1
fi
if ! "$VENV_DIR/bin/python" -c "import flask" >/dev/null 2>&1; then
    echo "Instaluję zależności backendu..."
    "$VENV_DIR/bin/python" -m pip install -r "$ROOT/backend/requirements.txt"
fi
if [ ! -d "$ROOT/frontend/node_modules" ]; then
    echo "Instaluję zależności frontendu..."
    (cd "$ROOT/frontend" && npm ci --no-audit --no-fund)
fi

(cd "$ROOT/backend" && exec "$VENV_DIR/bin/python" web_api.py) &
BACKEND_PID=$!
trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT INT TERM

echo "Backend startuje (PID $BACKEND_PID). Strona: http://localhost:5173  (Ctrl+C kończy)"
cd "$ROOT/frontend"
npm run dev
