#!/usr/bin/env bash
# Strona www z analizą na żywo albo analiza pliku, odpowiednik wykryj.cmd:
#   ./wykryj.sh --app                    strona: http://127.0.0.1:8000 (otwiera przeglądarkę)
#   ./wykryj.sh --app filmy/film.mp4     strona, film startuje od razu
#   ./wykryj.sh filmy/film.mp4           analiza całego filmu do backend/wyniki/
#   ./wykryj.sh zdjecie.jpg              pojazdy na zdjęciu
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

exec "$VENV_DIR/bin/python" "$ROOT/backend/detect_vehicles.py" --output-dir "$ROOT/backend/wyniki" "$@"
