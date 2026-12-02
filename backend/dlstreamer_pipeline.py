"""Analiza MP4 potokiem Intel DL Streamer.

DL Streamer dekoduje film (na iGPU, jeśli jest dostępne), uruchamia model kogutów
w `gvadetect` na wybranym urządzeniu, a `gvapython` (kafelki_gva.py) wykrywa
pojazdy i błyski, rysuje ramki i zapisuje JSONL. Opcjonalnie koduje wynik do MP4.

    python dlstreamer_pipeline.py film.mp4 --output wynik.mp4 --beacon-device GPU
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

HERE = Path(__file__).resolve().parent
# gvapython loads kafelki_gva.py without `__file__`; it finds the app through this variable.
os.environ["KAFELKI_APP_DIR"] = str(HERE)
BEACON_MODEL = HERE / "models" / "weights_openvino_model" / "weights.xml"
DEVICES = ("CPU", "GPU", "NPU")


def quote(value):
    """A property value for Gst.parse_launch."""
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def encoder():
    # vah264enc needs Intel's iGPU; openh264enc is the software fallback in the image.
    for name in ("vah264enc", "openh264enc"):
        if Gst.ElementFactory.find(name):
            return name
    raise RuntimeError("Brak enkodera H.264 (vah264enc ani openh264enc).")


def prepare_beacon_model(source, folder):
    """A copy of the YOLO26 IR that `gvadetect` can decode.

    The Ultralytics export says only `model_type=YOLO`; DL Streamer picks its output
    converter by name and needs `yolo_v26` for the end-to-end [1, N, 6] output.
    """
    from openvino import Core, save_model

    model = Core().read_model(str(source))
    model.set_rt_info("yolo_v26", ["model_info", "model_type"])
    target = Path(folder) / "beacons_dlstreamer.xml"
    save_model(model, str(target), compress_to_fp16=False)
    return target


def build_pipeline(args, json_path):
    kwarg = json.dumps({"device": args.device, "output": str(json_path)})
    parts = [
        f"filesrc location={quote(args.input)}",
        "decodebin3",
        "videoconvert",
        "video/x-raw,format=BGR",
        f"gvadetect model={quote(args.beacon_model)} device={args.beacon_device}"
        f" threshold={args.beacon_conf} inference-interval={args.beacon_interval}",
        "queue",
        f"gvapython module={quote(HERE / 'kafelki_gva.py')} class=EmergencyAnalysis kwarg={quote(kwarg)}",
        "gvafpscounter",
    ]
    if args.output:
        parts += [
            "videoconvert",
            "video/x-raw,format=I420",
            encoder(),
            "h264parse",
            "mp4mux",
            f"filesink location={quote(args.output)}",
        ]
    else:
        parts.append(f"fakesink sync={'true' if args.realtime else 'false'}")
    return " ! ".join(parts)


def run(description):
    pipeline = Gst.parse_launch(description)
    bus = pipeline.get_bus()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        while True:
            message = bus.timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.EOS | Gst.MessageType.ERROR)
            if message.type == Gst.MessageType.ERROR:
                error, debug = message.parse_error()
                raise RuntimeError(f"{error.message}\n{debug or ''}".strip())
            return
    finally:
        pipeline.set_state(Gst.State.NULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="Plik MP4")
    parser.add_argument("--output", type=Path, help="Zapisz MP4 z ramkami (domyślnie bez zapisu, tylko pomiar)")
    parser.add_argument("--json", type=Path, help="Plik JSONL z wynikami (domyślnie obok wejścia)")
    parser.add_argument("--device", choices=DEVICES, type=str.upper, default="CPU",
                        help="Urządzenie detektora pojazdów (Mayaku)")
    parser.add_argument("--beacon-device", choices=DEVICES, type=str.upper, default="CPU",
                        help="Urządzenie modelu kogutów w gvadetect")
    parser.add_argument("--beacon-model", type=Path, default=BEACON_MODEL)
    parser.add_argument("--beacon-conf", type=float, default=0.25)
    parser.add_argument("--beacon-interval", type=int, default=12,
                        help="Co ile klatek uruchamiać model kogutów (12 klatek to ok. 0,4 s przy 30 FPS)")
    parser.add_argument("--realtime", action="store_true",
                        help="Bez --output: odtwarzaj w tempie filmu zamiast najszybciej, jak się da")
    parser.add_argument("--print-pipeline", action="store_true", help="Wypisz potok i zakończ")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Brak pliku: {args.input}")
    if args.beacon_interval < 1:
        parser.error("--beacon-interval musi wynosić co najmniej 1.")
    json_path = args.json or Path("/tmp") / f"{args.input.stem}_dlstreamer.jsonl"

    Gst.init(None)
    workdir = tempfile.mkdtemp(prefix="kafelki-dls-")
    try:
        args.beacon_model = prepare_beacon_model(args.beacon_model, workdir)
        description = build_pipeline(args, json_path)
        if args.print_pipeline:
            print(description)
            return 0

        print(f"Potok:\n  {description.replace(' ! ', ' !\n  ')}\n", flush=True)
        start = time.perf_counter()
        try:
            run(description)
        except RuntimeError as error:
            print(f"Błąd potoku: {error}", file=sys.stderr)
            return 1
        elapsed = time.perf_counter() - start
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    records = [json.loads(line) for line in json_path.read_text(encoding="utf-8").splitlines()]
    active = sum(record["emergency_active"] for record in records)
    duration = records[-1]["timestamp_s"] if records else 0.0
    print(f"\nKlatki: {len(records)} w {elapsed:.1f} s = {len(records) / elapsed:.1f} FPS "
          f"(film trwa {duration:.1f} s)")
    print(f"Klatki z aktywnymi kogutami: {active} ({100 * active / max(1, len(records)):.1f}%)")
    print(f"JSONL: {json_path}")
    if args.output:
        print(f"MP4: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
