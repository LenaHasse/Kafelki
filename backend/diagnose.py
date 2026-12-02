"""Sprawdza, czy kontener widzi iGPU i NPU Intela, i mierzy modele na każdym urządzeniu.

Uruchomienie w kontenerze backendu (z katalogu głównego repozytorium):

    ./run-intel.sh diagnose            # albo: ./run-intel.sh diagnose filmy/film.mp4

Na końcu wypisuje zmienne KAFELKI_* z najszybszym urządzeniem dla każdego modelu.
Wklej je do pliku `.env` w katalogu głównym, a `docker compose` ich użyje.
"""
import argparse
import grp
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BEACON_MODEL = HERE / "models" / "weights_openvino_model" / "weights.xml"
REID_MODEL = HERE / "models" / "vehicle-reid-0001" / "osnet_ain_x1_0_vehicle_reid.onnx"
FRAME_BUDGET_MS = 1000 / 30
# The intel_vpu driver counts how long the NPU has been busy; it proves that work really ran there.
NPU_BUSY = Path("/sys/class/accel/accel0/device/npu_busy_time_us")
GST_ELEMENTS = ("gvadetect", "gvapython", "gvatrack", "vah264dec", "vah264enc", "vapostproc", "openh264enc")


def section(title):
    print(f"\n=== {title} ===")


def check_device_nodes():
    section("Urządzenia w kontenerze")
    groups = []
    for gid in os.getgroups():
        try:
            groups.append(grp.getgrgid(gid).gr_name)
        except KeyError:  # the host's render group has no name inside the container
            groups.append(str(gid))
    print(f"Użytkownik {os.getuid()}, grupy: {', '.join(sorted(groups))}")
    for folder, meaning in ((Path("/dev/dri"), "iGPU"), (Path("/dev/accel"), "NPU")):
        nodes = sorted(folder.glob("*")) if folder.is_dir() else []
        if not nodes:
            print(f"{meaning}: brak {folder}. Uruchom kontener przez run-intel.sh albo sprawdź sterownik na gospodarzu.")
            continue
        for node in nodes:
            access = "dostęp OK" if os.access(node, os.R_OK | os.W_OK) else "BRAK DOSTĘPU (grupa render?)"
            print(f"{meaning}: {node} – {access}")
    busy = npu_busy_us()
    if busy is not None:
        print(f"Licznik pracy NPU: {NPU_BUSY} = {busy} µs")


def openvino_devices():
    from openvino import Core

    section("OpenVINO")
    core = Core()
    import openvino

    print(f"Wersja {openvino.__version__}")
    devices = core.available_devices
    for device in devices:
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception as error:  # noqa: BLE001 - a broken plugin is a finding, not a crash
            name = f"(nie odczytano nazwy: {error})"
        print(f"{device}: {name}")
    if not any(d.startswith("GPU") for d in devices):
        print("Brak GPU w OpenVINO: iGPU nie jest widoczne w kontenerze.")
    if "NPU" not in devices:
        print("Brak NPU w OpenVINO: NPU nie jest widoczne w kontenerze.")
    return [d for d in devices if d in ("CPU", "GPU", "NPU") or d.startswith("GPU.")]


def gstreamer_elements():
    section("DL Streamer / GStreamer")
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
    except Exception as error:  # noqa: BLE001
        print(f"GStreamer niedostępny: {error}")
        return
    for name in GST_ELEMENTS:
        print(f"{name}: {'jest' if Gst.ElementFactory.find(name) else 'brak'}")
    if not Gst.ElementFactory.find("vah264dec"):
        print("Brak vah264dec: dekodowanie wideo pójdzie na CPU (VA działa tylko z iGPU Intela).")


def load_frames(video, count):
    if video:
        capture = cv2.VideoCapture(str(video))
        frames = []
        while len(frames) < count:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        if frames:
            return frames, f"{len(frames)} klatek z {video}"
        print(f"Nie odczytano {video}, używam klatek syntetycznych.")
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8) for _ in range(count)], \
        f"{count} klatek syntetycznych 1280x720"


def npu_busy_us():
    try:
        return int(NPU_BUSY.read_text().strip())
    except (OSError, ValueError):
        return None


def measure(run, frames, warmup=5):
    for frame in frames[:warmup]:
        run(frame)
    times = []
    for frame in frames[warmup:]:
        start = time.perf_counter()
        run(frame)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.mean(times), float(np.percentile(times, 95))


def benchmark(devices, frames):
    from beacon_detector import BeaconDetector
    from detect_vehicles import VehicleDetector
    from vehicle_reid import VehicleAppearanceModel

    crop = (0, 0, 200, 150)
    models = {
        "KAFELKI_DEVICE": ("Detektor pojazdów (Mayaku Nano)",
                           lambda d: VehicleDetector("nano", 0.4, device=d).detect),
        "KAFELKI_BEACON_DEVICE": ("Model kogutów (YOLO26)",
                                  lambda d: BeaconDetector(BEACON_MODEL, device=d, confidence=0.25).detect),
        "KAFELKI_REID_DEVICE": ("Vehicle Re-ID (OSNet)",
                                lambda d: (lambda m: lambda f: m.encode(f, crop))(VehicleAppearanceModel(REID_MODEL, d))),
    }
    best = {}
    for variable, (title, make) in models.items():
        section(title)
        results = {}
        for device in devices:
            try:
                start = time.perf_counter()
                run = make(device)
                compile_s = time.perf_counter() - start
                busy_before = npu_busy_us()
                mean, p95 = measure(run, frames)
                busy_after = npu_busy_us()
            except Exception as error:  # noqa: BLE001 - report and try the next device
                first_line = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
                print(f"{device}: NIE DZIAŁA – {first_line[:160]}")
                continue
            results[device] = mean
            line = f"{device}: średnio {mean:.1f} ms, p95 {p95:.1f} ms (wczytanie {compile_s:.1f} s)"
            if device == "NPU":
                if busy_before is None or busy_after is None:
                    line += " | licznik pracy NPU niedostępny"
                else:
                    busy_ms = (busy_after - busy_before) / 1000
                    verdict = "NPU NAPRAWDĘ LICZYŁO" if busy_ms > 0 else "UWAGA: NPU nie pracowało"
                    line += f" | NPU zajęte przez {busy_ms:.0f} ms pomiaru – {verdict}"
            print(line)
        if results:
            best[variable] = min(results, key=results.get)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", nargs="?", type=Path, help="MP4 do pomiaru (domyślnie klatki syntetyczne)")
    parser.add_argument("--frames", type=int, default=60, help="Liczba klatek na pomiar")
    parser.add_argument("--skip-benchmark", action="store_true", help="Tylko sprawdź urządzenia")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    check_device_nodes()
    devices = openvino_devices()
    gstreamer_elements()
    if args.skip_benchmark:
        return 0

    frames, source = load_frames(args.video, args.frames)
    section("Pomiar")
    print(f"Dane: {source}. Budżet czasu rzeczywistego przy 30 FPS: {FRAME_BUDGET_MS:.0f} ms na klatkę.")
    best = benchmark(devices, frames)

    section("Zalecane ustawienia (wklej do .env w katalogu głównym)")
    for variable, device in best.items():
        print(f"{variable}={device}")
    print("\nDetektor pojazdów działa na każdej klatce, więc to on decyduje o FPS. Model kogutów działa\n"
          "co 0,4 s, a Re-ID tylko co jakiś czas, więc warto je zdjąć z urządzenia detektora pojazdów,\n"
          "nawet jeśli tam byłyby minimalnie szybsze.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
