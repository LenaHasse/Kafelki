#!/usr/bin/env bash
# Kafelki w Dockerze z iGPU i NPU Intela (jeśli są dostępne na tym komputerze).
#
#   ./run-intel.sh                          zbuduj i uruchom backend + frontend: http://127.0.0.1:8080
#   ./run-intel.sh diagnose [film.mp4]      sprawdź, czy kontener widzi iGPU/NPU, i zmierz modele
#   ./run-intel.sh dlstreamer film.mp4 [opcje dlstreamer_pipeline.py]
#                                           analiza potokiem DL Streamer, wynik w ./wyniki/
#   ./run-intel.sh test                     testy jednostkowe w kontenerze
#   ./run-intel.sh down | logs | ps | ...   dowolne polecenie docker compose
set -euo pipefail
cd "$(dirname "$0")"

files=(-f compose.yaml)
if [ -e /dev/dri/renderD128 ]; then
    files+=(-f compose.intel.yaml)
    RENDER_GID=$(stat -c %g /dev/dri/renderD128)
    export RENDER_GID
else
    echo "Uwaga: brak /dev/dri/renderD128 – iGPU niedostępne, dekodowanie i modele pójdą na CPU." >&2
fi
if [ -e /dev/accel/accel0 ]; then
    files+=(-f compose.npu.yaml)
    ACCEL_GID=$(stat -c %g /dev/accel/accel0)
    export ACCEL_GID
else
    echo "Uwaga: brak /dev/accel/accel0 – NPU niedostępne (sterownik intel_vpu na gospodarzu?)." >&2
fi

compose() { docker compose "${files[@]}" "$@"; }

# Runs a one-off command in the backend container with the given file's folder mounted read-only.
run_with_video() {
    local video=$1
    shift
    mkdir -p wyniki
    local mounts=(-v "$PWD/wyniki:/data/wyniki")
    if [ -n "$video" ]; then
        [ -f "$video" ] || { echo "Brak pliku: $video" >&2; exit 1; }
        mounts+=(-v "$(cd "$(dirname "$video")" && pwd):/data/in:ro")
    fi
    compose run --rm --build "${mounts[@]}" backend "$@"
}

case "${1:-up}" in
    up)
        compose up --build -d
        echo "Gotowe: http://127.0.0.1:8080  (logi: ./run-intel.sh logs -f, zatrzymanie: ./run-intel.sh down)"
        ;;
    diagnose)
        video=${2:-}
        if [ -n "$video" ]; then
            run_with_video "$video" python diagnose.py "/data/in/$(basename "$video")"
        else
            run_with_video "" python diagnose.py
        fi
        ;;
    dlstreamer)
        [ $# -ge 2 ] || { echo "Użycie: $0 dlstreamer film.mp4 [opcje]" >&2; exit 1; }
        video=$2
        name=$(basename "$video" .mp4)
        shift 2
        run_with_video "$video" python dlstreamer_pipeline.py "/data/in/$(basename "$video")" \
            --output "/data/wyniki/${name}_dlstreamer.mp4" --json "/data/wyniki/${name}_dlstreamer.jsonl" "$@"
        ;;
    test)
        run_with_video "" python -m unittest test_emergency_lights
        ;;
    *)
        compose "$@"
        ;;
esac
