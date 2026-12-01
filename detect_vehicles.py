import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


MODELS = {"nano": "mayaku-n-det-street", "medium": "mayaku-m-det-street"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VEHICLE_CLASSES = {
    "bicycle", "bus", "car", "construction vehicle", "e-scooter",
    "emergency vehicle", "motorcycle", "three-wheeler", "trailer", "train", "truck",
}
TRACK_MAX_GAP_S = 0.35
TRACK_MIN_IOU = 0.25
VEHICLE_DUPLICATE_IOU = 0.85
FLASH_DEBOUNCE_S = 0.025
FLASH_MIN_INTERVAL_S = 0.12
FLASH_WINDOW_S = 2.0
FLASH_MIN_PULSES = 2
ROOF_MARGIN_ABOVE = 0.20
ROOF_DEPTH_INSIDE = 0.15
LIGHT_COLUMNS = ((0.12, 0.47), (0.325, 0.675), (0.53, 0.88))
RED_ROOF_SIDES = ((0.05, 0.47), (0.53, 0.95))
RED_LIGHT_CLASSES = {"car", "emergency vehicle", "truck"}
RED_FLASH_CONTRAST = 45
RED_FLASH_FLOOR = 55
BLUE_FLASH_CONTRAST = 65
BLUE_CONTRAST_MIN_PULSES = 3


def download_model(variant):
    from huggingface_hub import snapshot_download

    model = MODELS[variant]
    artifact = f"openvino/{model}-int8"
    snapshot = snapshot_download(
        f"enazif/{model}", allow_patterns=[f"{artifact}.xml", f"{artifact}.bin"]
    )
    return Path(snapshot) / f"{artifact}.xml"


class VehicleDetector:
    def __init__(self, variant, confidence):
        from mayaku import from_pretrained

        self.predict = from_pretrained(download_model(variant), device="cpu")
        self.vehicle_labels = {
            index: name for index, name in enumerate(self.predict.class_names)
            if name.strip().casefold() in VEHICLE_CLASSES
        }
        if not self.vehicle_labels:
            raise RuntimeError("Model nie zawiera oczekiwanych klas pojazdów.")
        self.confidence = confidence

    def detect(self, frame):
        detections = self.predict(frame, conf=self.confidence)
        height, width = frame.shape[:2]
        vehicles = []
        for box, score, label in zip(
            detections.boxes, detections.scores, detections.labels, strict=True
        ):
            vehicle_class = self.vehicle_labels.get(int(label))
            if vehicle_class is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            left = max(0, math.floor(x1))
            top = max(0, math.floor(y1))
            right = min(width, math.ceil(x2))
            bottom = min(height, math.ceil(y2))
            if right > left and bottom > top:
                vehicles.append({
                    "label": "vehicle",
                    "vehicle_class": vehicle_class,
                    "confidence": round(float(score), 6),
                    "box_2d": [left, top, right, bottom],
                })
        return vehicles


def box_iou(first, second):
    left, top, right, bottom = first
    other_left, other_top, other_right, other_bottom = second
    intersection = (
        max(0, min(right, other_right) - max(left, other_left))
        * max(0, min(bottom, other_bottom) - max(top, other_top))
    )
    union = (right - left) * (bottom - top)
    union += (other_right - other_left) * (other_bottom - other_top) - intersection
    return intersection / union


def remove_duplicate_vehicle_boxes(vehicles):
    by_confidence = sorted(
        range(len(vehicles)), key=lambda index: vehicles[index].get("confidence", 0.0), reverse=True
    )
    kept = []
    for index in by_confidence:
        box = vehicles[index]["box_2d"]
        if all(box_iou(box, vehicles[other]["box_2d"]) < VEHICLE_DUPLICATE_IOU for other in kept):
            kept.append(index)
    vehicles[:] = [vehicles[index] for index in sorted(kept)]


def roof_band(top, height):
    start = max(0, top - round(height * ROOF_MARGIN_ABOVE))
    end = top + round(height * ROOF_DEPTH_INSIDE)
    return start, end


def blue_light_regions(frame, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if min(width, height) < 24:
        return ((False, False),) * len(LIGHT_COLUMNS)

    start, end = roof_band(top, height)
    hsv = cv2.cvtColor(frame[start:end, left:right], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (98, 125, 225), (135, 255, 255))
    blue_tones = cv2.inRange(hsv, (95, 85, 100), (138, 255, 255))
    lit_tones = cv2.inRange(hsv, (95, 85, 205), (138, 255, 255))
    signals = []
    for column_start, column_end in LIGHT_COLUMNS:
        columns = slice(int(width * column_start), int(width * column_end))
        region = blue[:, columns]
        blue_pixels = cv2.countNonZero(region)
        tinted_pixels = cv2.countNonZero(blue_tones[:, columns])
        lit_pixels = cv2.countNonZero(lit_tones[:, columns])
        minimum_pixels = max(4, region.size * 0.001)
        light_started = (
            minimum_pixels <= blue_pixels <= region.size * 0.12
            and tinted_pixels < region.size * 0.60
            and lit_pixels <= max(3 * blue_pixels, region.size * 0.04)
        )
        light_continues = lit_pixels >= minimum_pixels
        signals.append((light_started, light_continues))
    return signals


def blue_roof_levels(frame, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    start, _ = roof_band(top, height)
    if start == top or min(width, height) < 15:
        return (0.0,) * len(LIGHT_COLUMNS)

    blue, _, red = cv2.split(frame[start:top, left:right].astype(np.int16))
    difference = blue - red
    strength = np.where((blue >= 170) & (difference >= 22), difference, 0)
    levels = []
    for first, last in LIGHT_COLUMNS:
        pixels = strength[:, int(width * first):int(width * last)].ravel()
        levels.append(float(np.partition(pixels, -12)[-12:].mean()) if pixels.size >= 12 else 0.0)
    return levels


def red_roof_levels(frame, box, vehicle_boxes):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if min(width, height) < 15:
        return (0.0, 0.0)

    start, end = roof_band(top, height)
    blue, green, red = cv2.split(frame[start:end, left:right].astype(np.int16))
    # Red strobes may have a pale center and a pink halo in compressed video.
    strength = np.where((red >= 150) & (red - blue >= 12), np.maximum(red - green, 0), 0)
    for other in vehicle_boxes:
        if other is box or box_iou(box, other) >= 0.70:
            continue
        x1, y1, x2, y2 = other
        overlap_left, overlap_right = max(0, x1 - left), min(width, x2 - left)
        overlap_top, overlap_bottom = max(0, y1 - start), min(end - start, y2 - start)
        if overlap_left < overlap_right and overlap_top < overlap_bottom:
            strength[overlap_top:overlap_bottom, overlap_left:overlap_right] = 0

    levels = []
    for side_start, side_end in RED_ROOF_SIDES:
        values = strength[:, int(width * side_start):int(width * side_end)].ravel()
        levels.append(float(np.partition(values, -4)[-4:].mean()))
    return levels


@dataclass
class FlashSignal:
    lit: bool = False
    transition_since: float | None = None
    rises: deque[float] = field(default_factory=deque)
    active_until: float = -math.inf

    def update(self, light_started, light_continues, timestamp):
        light_visible = light_continues if self.lit else light_started
        if light_visible == self.lit:
            self.transition_since = None
        elif self.transition_since is None:
            self.transition_since = timestamp
        elif timestamp - self.transition_since >= FLASH_DEBOUNCE_S:
            self.lit = light_visible
            self.transition_since = None
            if self.lit and (not self.rises or timestamp - self.rises[-1] >= FLASH_MIN_INTERVAL_S):
                while self.rises and timestamp - self.rises[0] > FLASH_WINDOW_S:
                    self.rises.popleft()
                self.rises.append(timestamp)
                if len(self.rises) >= FLASH_MIN_PULSES:
                    self.active_until = timestamp + FLASH_WINDOW_S
        return timestamp < self.active_until


@dataclass
class ContrastFlashSignal:
    high: bool = False
    extreme: float | None = 0
    rises: deque[float] = field(default_factory=deque)

    def update(self, level, timestamp, contrast, floor, pulses):
        while self.rises and timestamp - self.rises[0] > FLASH_WINDOW_S:
            self.rises.popleft()
        if self.extreme is None:
            self.extreme = level
        if self.high:
            self.extreme = max(self.extreme, level)
            if self.extreme - level >= contrast:
                self.high = False
                self.extreme = level
        else:
            self.extreme = min(self.extreme, level)
            if level >= floor and level - self.extreme >= contrast:
                self.high = True
                self.extreme = level
                if not self.rises or timestamp - self.rises[-1] >= FLASH_MIN_INTERVAL_S:
                    self.rises.append(timestamp)
        return len(self.rises) >= pulses


@dataclass
class VehicleTrack:
    box: list[int]
    last_seen: float
    signals: list[FlashSignal] = field(default_factory=lambda: [
        FlashSignal() for _ in LIGHT_COLUMNS
    ])
    roof_signals: tuple[ContrastFlashSignal, ContrastFlashSignal] = field(
        default_factory=lambda: (ContrastFlashSignal(), ContrastFlashSignal())
    )
    blue_contrast_signals: list[ContrastFlashSignal] = field(default_factory=list)


class EmergencyLightTracker:
    def __init__(self, *, blue_contrast=False):
        self.tracks = {}
        self.next_id = 1
        self.blue_contrast = blue_contrast

    def update(self, frame, vehicles, timestamp):
        remove_duplicate_vehicle_boxes(vehicles)
        self.tracks = {
            track_id: track for track_id, track in self.tracks.items()
            if timestamp - track.last_seen <= TRACK_MAX_GAP_S
        }
        matches = []
        for index, vehicle in enumerate(vehicles):
            for track_id, track in self.tracks.items():
                overlap = box_iou(vehicle["box_2d"], track.box)
                if overlap >= TRACK_MIN_IOU:
                    matches.append((overlap, index, track_id))

        assignments = {}
        assigned_tracks = set()
        for _, index, track_id in sorted(matches, reverse=True):
            if index not in assignments and track_id not in assigned_tracks:
                assignments[index] = track_id
                assigned_tracks.add(track_id)

        vehicle_boxes = [vehicle["box_2d"] for vehicle in vehicles]
        for index, vehicle in enumerate(vehicles):
            box = vehicle["box_2d"]
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = VehicleTrack(box, timestamp)
                if self.blue_contrast:
                    self.tracks[track_id].blue_contrast_signals = [
                        ContrastFlashSignal(extreme=None) for _ in LIGHT_COLUMNS
                    ]

            track = self.tracks[track_id]
            track.box = box
            track.last_seen = timestamp
            if self.blue_contrast:
                active_regions = [
                    signal.update(level, timestamp, BLUE_FLASH_CONTRAST, 0, BLUE_CONTRAST_MIN_PULSES)
                    for signal, level in zip(track.blue_contrast_signals, blue_roof_levels(frame, box), strict=True)
                ]
            else:
                active_regions = [
                    signal.update(started, continues, timestamp)
                    for signal, (started, continues) in zip(track.signals, blue_light_regions(frame, box), strict=True)
                ]
            colors = ["blue"] if any(active_regions) else []
            if vehicle.get("vehicle_class") in RED_LIGHT_CLASSES:
                roof_active = [
                    signal.update(level, timestamp, RED_FLASH_CONTRAST, RED_FLASH_FLOOR, FLASH_MIN_PULSES)
                    for signal, level in zip(
                        track.roof_signals, red_roof_levels(frame, box, vehicle_boxes), strict=True
                    )
                ]
                if all(roof_active):
                    colors.append("red")
            vehicle["track_id"] = track_id
            vehicle["emergency_lights_active"] = bool(colors)
            vehicle["emergency_light_colors"] = colors


def annotate(frame, vehicles):
    for vehicle in vehicles:
        active = vehicle.get("emergency_lights_active", False)
        color = (255, 130, 0) if active else (0, 220, 100)
        label = "AKTYWNE KOGUTY" if active else f"vehicle {vehicle['confidence']:.2f}"
        if "track_id" in vehicle:
            label = f"{label} ID {vehicle['track_id']}"
        left, top, right, bottom = vehicle["box_2d"]
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
        cv2.putText(
            frame, label, (left, max(16, top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )


def process_image(source, media_path, data_path, detector):
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"Nie można odczytać zdjęcia: {source}")
    vehicles = detector.detect(frame)
    annotate(frame, vehicles)
    if not cv2.imwrite(str(media_path), frame):
        raise OSError("Nie udało się zapisać obrazu wynikowego.")
    data_path.write_text(json.dumps({"vehicles": vehicles}, indent=2) + "\n", encoding="utf-8")
    return 1


def process_video(source, media_path, data_path, detector, *, blue_contrast=False):
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Nie można odczytać pierwszej klatki: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Nie można ustalić liczby klatek na sekundę: {source}")
        height, width = frame.shape[:2]
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(media_path),
        ]

        tracker = EmergencyLightTracker(blue_contrast=blue_contrast)
        frame_index = 0
        with (
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
            data_path.open("w", encoding="utf-8") as data_file,
        ):
            while ok:
                if frame.shape[:2] != (height, width):
                    raise ValueError("Rozdzielczość klatek zmienia się w trakcie filmu.")
                timestamp = frame_index / fps
                vehicles = detector.detect(frame)
                tracker.update(frame, vehicles, timestamp)
                annotate(frame, vehicles)
                encoder.stdin.write(frame.tobytes())
                record = {
                    "frame_index": frame_index,
                    "timestamp_s": round(timestamp, 6),
                    "vehicles": vehicles,
                }
                data_file.write(json.dumps(record) + "\n")
                frame_index += 1
                ok, frame = capture.read()
        if encoder.returncode != 0:
            raise OSError(f"FFmpeg nie zapisał wynikowego MP4 (kod {encoder.returncode}).")
        return frame_index
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description="Wykrywanie pojazdów na zdjęciu lub w MP4.")
    parser.add_argument("input", type=Path, help="Ścieżka do zdjęcia lub MP4")
    parser.add_argument("--model", choices=MODELS, default="nano")
    parser.add_argument("--conf", type=float, default=0.4, help="Próg pewności od 0 do 1")
    parser.add_argument("--output-dir", type=Path, default=Path("wyniki"))
    parser.add_argument(
        "--blue-contrast", action=argparse.BooleanOptionalAction, default=True,
        help="Wykrywaj niebieskie błyski nad dachem na podstawie zmian kontrastu w filmie (domyślnie)",
    )
    args = parser.parse_args()

    source = args.input.expanduser()
    extension = source.suffix.lower()
    if not source.is_file():
        parser.error(f"Brak pliku: {source}")
    if extension != ".mp4" and extension not in IMAGE_EXTENSIONS:
        parser.error("Podaj zdjęcie (np. JPG, PNG, WebP) lub plik MP4.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf musi mieścić się w zakresie od 0 do 1.")

    is_video = extension == ".mp4"
    if is_video and shutil.which("ffmpeg") is None:
        parser.error("Zapis MP4 wymaga FFmpeg z enkoderem libx264. Użyj Dockera lub zainstaluj FFmpeg.")
    output_dir = args.output_dir.expanduser()
    prefix = f"{source.stem}_vehicles"
    media_path = output_dir / (prefix + (".mp4" if is_video else ".png"))
    data_path = output_dir / (prefix + (".jsonl" if is_video else ".json"))

    try:
        for path in (media_path, data_path):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Plik już istnieje: {path}. Użyj innego --output-dir.")
        print(f"Ładowanie Mayaku Street ({args.model}, OpenVINO INT8 na CPU)...", flush=True)
        detector = VehicleDetector(args.model, args.conf)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Windows keeps the files' permissions when they are renamed.
        staging_dir = output_dir / f".kafelki-{uuid4().hex}"
        staging_dir.mkdir()
        staged_media = staging_dir / media_path.name
        staged_data = staging_dir / data_path.name
        try:
            if is_video:
                frame_count = process_video(
                    source, staged_media, staged_data, detector, blue_contrast=args.blue_contrast
                )
            else:
                frame_count = process_image(source, staged_media, staged_data, detector)
            staged_media.rename(media_path)
            staged_data.rename(data_path)
        finally:
            staged_media.unlink(missing_ok=True)
            staged_data.unlink(missing_ok=True)
            staging_dir.rmdir()
    except Exception as error:
        print(f"Błąd: {error}", file=sys.stderr)
        return 1

    print(f"Przetworzono {frame_count} kl.\nPodgląd: {media_path}\nDetekcje: {data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
