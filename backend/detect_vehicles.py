import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Event, Thread
from uuid import uuid4

import cv2
import numpy as np

from beacon_detector import BeaconDetector
from vehicle_reid import VehicleAppearanceModel, VehicleReID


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
# The gap between the sides keeps one red patch in the middle (a red car body,
# a reflection in the windshield) from passing as two alternating lamps.
RED_ROOF_SIDES = ((0.05, 0.47), (0.53, 0.95))
RED_LIGHT_CLASSES = {"car", "emergency vehicle", "truck"}
# Below this width a red car body fills the roof band and compression flicker looks like a flash.
RED_MIN_VEHICLE_WIDTH = 40
TORCH_DECODE_THREADS = 4
RED_FLASH_CONTRAST = 45
RED_FLASH_FLOOR = 55
BLUE_FLASH_CONTRAST = 65
BLUE_CONTRAST_MIN_PULSES = 3
EMERGENCY_BLUE_FLASH_CONTRAST = 25
# After this many frames labelled "emergency vehicle" a track gets the lower blue flash contrast.
# A single label is not enough: the model sometimes gives it to an ordinary SUV for one frame.
# The label alone never marks a vehicle: it is privileged only with its lights on.
EMERGENCY_TRACK_LABELS = 3
BEACON_MAX_AGE_S = 1.0
BEACON_HISTORY_S = FLASH_WINDOW_S + BEACON_MAX_AGE_S
EMERGENCY_CLASS = "emergency vehicle"


def download_model(variant):
    from huggingface_hub import snapshot_download

    model = MODELS[variant]
    artifact = f"openvino/{model}-int8"
    snapshot = snapshot_download(
        f"enazif/{model}", allow_patterns=[f"{artifact}.xml", f"{artifact}.bin"]
    )
    return Path(snapshot) / f"{artifact}.xml"


def tune_mayaku_runtime(predict, device):
    """Compile the Mayaku IR for low latency on the requested device.

    Mayaku 3.1 compiles OpenVINO IR on the CPU whatever device it is given and
    leaves PyTorch on all cores, so its decoding fights OpenVINO for threads.
    On a 16-thread CPU this cuts one frame from ~34 ms to ~22 ms.
    """
    import torch
    from openvino import Core

    torch.set_num_threads(min(TORCH_DECODE_THREADS, os.cpu_count() or 1))
    session = getattr(predict, "_session", None)
    compiled = getattr(session, "_compiled", None)
    if compiled is None or not hasattr(session, "_ports"):
        return
    names = [port.get_any_name() for port in session._ports]
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if device == "CPU":
        config["INFERENCE_PRECISION_HINT"] = "f32"
    core = Core()
    session._compiled = core.compile_model(core.read_model(predict.model_path), device, config)
    session._ports = [session._compiled.output(name) for name in names]


class VehicleDetector:
    def __init__(self, variant, confidence, *, device="CPU"):
        from mayaku import from_pretrained

        model_path = download_model(variant)
        self.predict = from_pretrained(model_path, device=device)
        self.predict.model_path = str(model_path)
        tune_mayaku_runtime(self.predict, device)
        # Mayaku warns about its decode settings on every call.
        warnings.filterwarnings("ignore", message="predictions use conf", category=UserWarning)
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
        vehicle = vehicles[index]
        box = vehicle["box_2d"]
        duplicate_of = next(
            (other for other in kept if box_iou(box, vehicles[other]["box_2d"]) >= VEHICLE_DUPLICATE_IOU), None
        )
        if duplicate_of is None:
            kept.append(index)
        elif vehicle.get("vehicle_class") == EMERGENCY_CLASS:
            # The model often labels one fire truck both "truck" and "emergency vehicle".
            # Keep the stronger box, but do not lose the emergency evidence.
            survivor = vehicles[duplicate_of]
            survivor["emergency_class_confidence"] = max(
                survivor.get("emergency_class_confidence", 0.0), vehicle.get("confidence", 0.0)
            )
    vehicles[:] = [vehicles[index] for index in sorted(kept)]


def emergency_class_confidence(vehicle):
    own = vehicle.get("confidence", 0.0) if vehicle.get("vehicle_class") == EMERGENCY_CLASS else 0.0
    return max(own, vehicle.get("emergency_class_confidence", 0.0))


def roof_band(top, height):
    start = max(0, top - round(height * ROOF_MARGIN_ABOVE))
    end = top + round(height * ROOF_DEPTH_INSIDE)
    return start, end


def match_beacons(detections, vehicle_boxes):
    matches = {}
    for beacon in detections:
        x1, y1, x2, y2 = beacon.box
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        candidates = []
        for track_id, (left, top, right, bottom) in vehicle_boxes:
            width, height = right - left, bottom - top
            start, end = roof_band(top, height)
            if left <= x < right and start <= y < end:
                distance = abs(y - top) / height + abs(x - (left + right) / 2) / width
                candidates.append((distance, track_id))
        if candidates:
            _, track_id = min(candidates)
            previous = matches.get(track_id)
            if previous is None or beacon.confidence > previous.confidence:
                matches[track_id] = beacon
    return matches


class BeaconSupport:
    def __init__(self, detector, interval, *, asynchronous):
        self.detector = detector
        self.interval = interval
        self.executor = ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.pending = None
        self.next_scan = 0.0
        self.sightings = {}
        # Flash history outlives a sighting, so one missed scan does not reset the pulse count.
        self.history = {}
        self.error_reported = False

    def remember(self, detections, boxes, timestamp):
        boxes_by_id = dict(boxes)
        for track_id, beacon in match_beacons(detections, boxes).items():
            left, top, right, bottom = boxes_by_id[track_id]
            width, height = right - left, bottom - top
            x1, y1, x2, y2 = beacon.box
            relative_box = ((x1 - left) / width, (y1 - top) / height, (x2 - left) / width, (y2 - top) / height)
            previous = self.history.get(track_id)
            if previous is not None and timestamp - previous[0] <= BEACON_HISTORY_S and box_iou(previous[1], relative_box) >= 0.3:
                signals = previous[2]
            else:
                signals = ContrastFlashSignal(extreme=None), ContrastFlashSignal(extreme=None)
            self.history[track_id] = timestamp, relative_box, signals
            self.sightings[track_id] = timestamp, beacon, relative_box, signals

    def update(self, frame, vehicles, timestamp):
        if self.pending is not None and self.pending[0].done():
            future, boxes, scanned_at = self.pending
            self.pending = None
            try:
                self.remember(future.result(), boxes, scanned_at)
            except Exception as error:
                if not self.error_reported:
                    print(f"Detektor kogutów zgłosił błąd: {error}", file=sys.stderr)
                    self.error_reported = True

        if vehicles and self.pending is None and timestamp >= self.next_scan:
            boxes = [(v["track_id"], v["box_2d"]) for v in vehicles]
            self.next_scan = timestamp + self.interval
            if self.executor is None:
                self.remember(self.detector.detect(frame), boxes, timestamp)
            else:
                future = self.executor.submit(self.detector.detect, frame.copy())
                self.pending = future, boxes, timestamp

        self.sightings = {
            track_id: sighting for track_id, sighting in self.sightings.items()
            if timestamp - sighting[0] <= BEACON_MAX_AGE_S
        }
        self.history = {
            track_id: entry for track_id, entry in self.history.items()
            if timestamp - entry[0] <= BEACON_HISTORY_S
        }
        for vehicle in vehicles:
            sighting = self.sightings.get(vehicle["track_id"])
            if sighting is None:
                vehicle["beacon"] = None
            else:
                scanned_at, beacon, relative_box, (blue_signal, red_signal) = sighting
                blue_level, red_level = beacon_levels(frame, vehicle["box_2d"], relative_box)
                blue_active = blue_signal.update(
                    blue_level, timestamp, BLUE_FLASH_CONTRAST, 0, BLUE_CONTRAST_MIN_PULSES,
                )
                red_active = red_signal.update(
                    red_level, timestamp, RED_FLASH_CONTRAST, RED_FLASH_FLOOR, BLUE_CONTRAST_MIN_PULSES,
                )
                vehicle["beacon"] = {
                    "class_id": beacon.class_id,
                    "confidence": round(beacon.confidence, 6),
                    "age_s": round(timestamp - scanned_at, 3),
                    "blue_flashing": blue_active,
                    "red_flashing": red_active,
                    "box_2d": project_beacon_box(vehicle["box_2d"], relative_box, frame.shape),
                }
                colors = vehicle["emergency_light_colors"]
                if blue_active and "blue" not in colors:
                    colors.insert(0, "blue")
                if red_active and "red" not in colors:
                    colors.append("red")
                if colors:
                    vehicle["emergency_lights_active"] = True

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)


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


def blue_pixel_strength(image):
    blue, _, red = cv2.split(image.astype(np.int16))
    difference = blue - red
    return np.where((blue >= 170) & (difference >= 22), difference, 0)


def strong_blue_level(strength):
    pixels = strength.ravel()
    return float(np.partition(pixels, -12)[-12:].mean()) if pixels.size >= 12 else 0.0


def project_beacon_box(vehicle_box, relative_box, frame_shape):
    left, top, right, bottom = vehicle_box
    width, height = right - left, bottom - top
    x1, y1, x2, y2 = relative_box
    frame_height, frame_width = frame_shape[:2]
    return [max(0, round(left + x1 * width)), max(0, round(top + y1 * height)),
            min(frame_width, round(left + x2 * width)), min(frame_height, round(top + y2 * height))]


def red_pixel_strength(image):
    blue, green, red = cv2.split(image.astype(np.int16))
    # Red strobes may have a pale center and a pink halo in compressed video.
    return np.where((red >= 150) & (red - blue >= 12), np.maximum(red - green, 0), 0)


def beacon_levels(frame, vehicle_box, relative_box):
    """Return (blue, red) brightness levels around a lamp found by the beacon model."""
    left, top, right, bottom = vehicle_box
    width, height = right - left, bottom - top
    start, end = roof_band(top, height)
    x1, y1, x2, y2 = relative_box
    margin_x = max(2, round((x2 - x1) * width * 0.25))
    margin_y = max(2, round((y2 - y1) * height * 0.25))
    x1 = max(left, math.floor(left + x1 * width) - margin_x)
    x2 = min(right, math.ceil(left + x2 * width) + margin_x)
    y1 = max(start, math.floor(top + y1 * height) - margin_y)
    y2 = min(end, math.ceil(top + y2 * height) + margin_y)
    if x1 >= x2 or y1 >= y2:
        return 0.0, 0.0
    region = frame[y1:y2, x1:x2]
    return strong_blue_level(blue_pixel_strength(region)), strong_blue_level(red_pixel_strength(region))


def blue_roof_levels(frame, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    start, end = roof_band(top, height)
    if start >= end or min(width, height) < 15:
        return (0.0,) * len(LIGHT_COLUMNS)

    # The detector box usually contains the light bar, so look inside it too.
    strength = blue_pixel_strength(frame[start:end, left:right])
    return [strong_blue_level(strength[:, int(width * first):int(width * last)]) for first, last in LIGHT_COLUMNS]


def red_roof_levels(frame, box, vehicle_boxes):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if min(width, height) < 15:
        return (0.0, 0.0)

    start, end = roof_band(top, height)
    strength = red_pixel_strength(frame[start:end, left:right])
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
        default_factory=lambda: (ContrastFlashSignal(extreme=None), ContrastFlashSignal(extreme=None))
    )
    blue_contrast_signals: list[ContrastFlashSignal] = field(default_factory=list)
    emergency_labels: int = 0
    emergency: bool = False

    def add_emergency_evidence(self, confidence):
        """The class label flickers between "truck" and "emergency vehicle" from frame to frame.
        Once a track has collected enough labels, it stays an emergency vehicle."""
        if confidence > 0:
            self.emergency_labels += 1
            self.emergency = self.emergency_labels >= EMERGENCY_TRACK_LABELS


class EmergencyLightTracker:
    def __init__(self, *, blue_contrast=False, beacons=None, reid=None, reid_background=False):
        self.tracks = {}
        self.next_id = 1
        self.blue_contrast = blue_contrast
        self.beacons = beacons
        self.reid = reid
        if self.reid is not None:
            self.reid.begin_source(background=reid_background)

    def update(self, frame, vehicles, timestamp):
        remove_duplicate_vehicle_boxes(vehicles)
        if self.reid is not None and self.reid.is_scene_cut(frame):
            self.tracks.clear()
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
            track.add_emergency_evidence(emergency_class_confidence(vehicle))
            if self.blue_contrast:
                # Small or distant beacons in daylight flash with a low contrast. Accept that only
                # on a vehicle the model already recognised as an emergency vehicle.
                contrast = EMERGENCY_BLUE_FLASH_CONTRAST if track.emergency else BLUE_FLASH_CONTRAST
                active_regions = [
                    signal.update(level, timestamp, contrast, 0, BLUE_CONTRAST_MIN_PULSES)
                    for signal, level in zip(track.blue_contrast_signals, blue_roof_levels(frame, box), strict=True)
                ]
            else:
                active_regions = [
                    signal.update(started, continues, timestamp)
                    for signal, (started, continues) in zip(track.signals, blue_light_regions(frame, box), strict=True)
                ]
            colors = ["blue"] if any(active_regions) else []
            if vehicle.get("vehicle_class") in RED_LIGHT_CLASSES and box[2] - box[0] >= RED_MIN_VEHICLE_WIDTH:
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

        if self.beacons is not None:
            self.beacons.update(frame, vehicles, timestamp)
        if self.reid is not None:
            self.reid.update(frame, vehicles, timestamp, self.tracks)


def visible_flash_box(frame, box, colors):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    start, end = roof_band(top, height)
    first, last = left + int(width * 0.12), right - int(width * 0.12)
    if start >= end or first >= last:
        return None

    blue, green, red = cv2.split(frame[start:end, first:last].astype(np.int16))
    mask = np.zeros(blue.shape, dtype=np.uint8)
    if "blue" in colors:
        mask |= ((blue >= 170) & (blue - red >= 65)).astype(np.uint8)
    if "red" in colors:
        mask |= ((red >= 150) & (red - blue >= 12) & (red - green >= 55)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= 4]
    if not candidates:
        return None
    best = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA] / (1 + abs(start + centers[i, 1] - top)))
    x, y, w, h, _ = map(int, stats[best])
    return [max(first, first + x - 2), max(start, start + y - 2),
            min(last, first + x + w + 2), min(end, start + y + h + 2)]


def annotate(frame, vehicles, *, emergency_only=False):
    if emergency_only:
        vehicles = [vehicle for vehicle in vehicles if vehicle.get("emergency_lights_active", False)]
    lamps = []

    for vehicle in vehicles:
        active = vehicle.get("emergency_lights_active", False)
        beacon = vehicle.get("beacon")
        lamp_box = beacon.get("box_2d") if beacon is not None else None

        if lamp_box is None and active:
            lamp_box = visible_flash_box(
                frame,
                vehicle["box_2d"],
                vehicle.get("emergency_light_colors", [])
            )

        if lamp_box is not None:
            lamps.append(lamp_box)


    for vehicle in vehicles:
        # A vehicle is privileged only while its warning lights are on, whatever its class.
        active = vehicle.get("emergency_lights_active", False)
        color = (255, 130, 0) if active else (0, 220, 100)
        label = "AKTYWNE KOGUTY" if active else f"vehicle {vehicle['confidence']:.2f}"
        if emergency_only:
            label = f"{vehicle['confidence']:.0%} {label}"
        if "track_id" in vehicle:
            track_id = vehicle["track_id"]
            label = f"{label} ID {track_id if track_id is not None else '...'}"
        left, top, right, bottom = vehicle["box_2d"]
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
        label_x = left
        if emergency_only:
            (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_x = max(0, min(left, frame.shape[1] - label_width))
        cv2.putText(
            frame, label, (label_x, max(16, top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )

    for left, top, right, bottom in lamps:
        if left < right and top < bottom:
            cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), (185, 55, 255), 2)

def draw_json_overlay(frame, record):
    emergency = record.get("emergency_active", False)
    vehicles = record.get("vehicles", [])

    color = (0, 0, 255) if emergency else (0, 220, 100)

    lines = [
        f"Emergency active: {'YES' if emergency else 'NO'}",
        f"Vehicles detected: {len(vehicles)}",
    ]

    for i, vehicle in enumerate(vehicles):
        lights = vehicle.get("emergency_lights_active", False)

        lines.append(
            f"Vehicle {i + 1}: confidence {vehicle['confidence']:.2f}"
        )

    x, y = 20, 35

    for line in lines:
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 30

def process_image(source, media_path, data_path, detector):
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"Nie można odczytać zdjęcia: {source}")
    vehicles = detector.detect(frame)
    annotate(frame, vehicles)
    if not cv2.imwrite(str(media_path), frame):
        raise OSError("Nie udało się zapisać obrazu wynikowego.")
    data_path.write_text(
        json.dumps(create_output_json(vehicles), indent=2) + "\n",
        encoding="utf-8"
    )
    return 1

def create_output_json(vehicles):
    return {
        "emergency_active": any(
            vehicle.get("emergency_lights_active", False)
            for vehicle in vehicles
        ),
        "vehicles": [
            {
                "confidence": vehicle["confidence"],
                "box_2d": vehicle["box_2d"],
            }
            for vehicle in vehicles
        ],
    }


def process_video(source, media_path, data_path, detector, *, blue_contrast=False, beacons=None, reid=None,
                  include_frame_details=False, emergency_only=False):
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

        tracker = EmergencyLightTracker(blue_contrast=blue_contrast, beacons=beacons, reid=reid)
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
                annotate(frame, vehicles, emergency_only=emergency_only)
                encoder.stdin.write(frame.tobytes())
                record = create_output_json(vehicles)
                if include_frame_details:
                    record.update(frame_index=frame_index, timestamp_s=timestamp, vehicles=vehicles)
                data_file.write(json.dumps(record) + "\n")
                frame_index += 1
                ok, frame = capture.read()
        if encoder.returncode != 0:
            raise OSError(f"FFmpeg nie zapisał wynikowego MP4 (kod {encoder.returncode}).")
        return frame_index
    finally:
        capture.release()


def process_live(capture, detector, output, *, blue_contrast, preview=False, beacons=None, reid=None,
                 stop_event=None, on_frame=None, include_frame_details=False, emergency_only=False,
                 overlay=True):
    tracker = EmergencyLightTracker(blue_contrast=blue_contrast, beacons=beacons, reid=reid, reid_background=True)
    available = Condition()
    stop = stop_event if stop_event is not None else Event()
    latest = None
    finished = False
    read_error = None
    start = time.monotonic()
    window = "Kafelki Live"

    def read_frames():
        nonlocal latest, finished, read_error
        index = 0
        try:
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                now = time.monotonic()
                timestamp = getattr(capture, "timestamp_s", now - start)
                with available:
                    latest = (index, now, timestamp, frame)
                    index += 1
                    available.notify()
        except Exception as error:
            read_error = error
        finally:
            with available:
                finished = True
                available.notify()
            capture.release()

    reader = Thread(target=read_frames, daemon=True)
    reader.start()
    processed = 0
    last_index = -1
    try:
        while True:
            with available:
                available.wait_for(lambda: latest is not None or finished or stop.is_set(), timeout=0.1)
                if stop.is_set():
                    return processed
                if latest is None:
                    if not finished:
                        continue
                    if read_error is not None:
                        raise read_error
                    return processed
                index, captured_at, timestamp, frame = latest
                latest = None

            vehicles = detector.detect(frame)
            tracker.update(frame, vehicles, timestamp)
            record = {
                "frame_index": index,
                "timestamp_s": round(timestamp, 6),
                "skipped_frames": index - last_index - 1,
                "processing_latency_ms": round((time.monotonic() - captured_at) * 1000, 2),
                **create_output_json(vehicles),
            }
            if include_frame_details:
                record["vehicles"] = vehicles
            if output is not None:
                print(json.dumps(record), file=output, flush=True)
            processed += 1
            last_index = index

            if preview or on_frame is not None:
                annotate(frame, vehicles, emergency_only=emergency_only)
                if overlay:
                    draw_json_overlay(frame, record)
            if on_frame is not None:
                on_frame(frame, record)
            if preview:
                cv2.imshow(window, frame)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    return processed
    finally:
        stop.set()
        reader.join(timeout=3.5)
        if beacons is not None:
            beacons.close()
        if reid is not None:
            reid.end_source()
        if preview and processed:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Wykrywanie pojazdów na zdjęciu, w MP4 lub na żywo.")
    parser.add_argument("input", nargs="?", type=Path, help="Ścieżka do zdjęcia lub MP4")
    parser.add_argument("--app", action="store_true", help="Otwórz okno i analizuj MP4 w trakcie odtwarzania")
    live = parser.add_mutually_exclusive_group()
    live.add_argument("--camera", type=int, help="Numer lokalnej kamery, np. 0")
    live.add_argument("--stream", help="Adres strumienia, np. RTSP")
    parser.add_argument("--preview", action="store_true", help="Pokaż okno w trybie live (wymaga OpenCV z GUI)")
    parser.add_argument("--device", choices=("CPU", "GPU", "NPU"), type=str.upper, help="Urządzenie OpenVINO")
    parser.add_argument("--model", choices=MODELS, default="nano")
    parser.add_argument("--conf", type=float, default=0.4, help="Próg pewności od 0 do 1")
    parser.add_argument("--beacon-model", type=Path, help="Eksport OpenVINO (.xml) wytrenowanego detektora lamp")
    parser.add_argument("--beacon-device", choices=("CPU", "GPU", "NPU"), type=str.upper, default="CPU", help="Urządzenie OpenVINO dla detektora lamp")
    parser.add_argument("--beacon-conf", type=float, default=0.25, help="Próg pewności detektora lamp")
    parser.add_argument("--beacon-interval", type=float, default=0.4, help="Odstęp w sekundach między uruchomieniami detektora lamp")
    parser.add_argument("--vehicle-reid", action=argparse.BooleanOptionalAction,
                        help="Odzyskuj ID pojazdów po zniknięciu lub zmianie ujęcia (domyślnie w aplikacji)")
    parser.add_argument("--reid-model", type=Path, help="Ścieżka do modelu Vehicle Re-ID (.onnx)")
    parser.add_argument("--reid-device", choices=("CPU", "GPU", "NPU"), type=str.upper, default="CPU",
                        help="Urządzenie OpenVINO dla modelu Vehicle Re-ID")
    parser.add_argument("--output-dir", type=Path, default=Path("wyniki"))
    parser.add_argument(
        "--blue-contrast", action=argparse.BooleanOptionalAction, default=True,
        help="Wykrywaj niebieskie błyski nad dachem na podstawie zmian kontrastu w filmie (domyślnie)",
    )
    args = parser.parse_args()

    live_mode = args.camera is not None or args.stream is not None
    app_mode = args.app or (not live_mode and args.input is None)
    if live_mode and (args.input is not None or app_mode):
        parser.error("Podaj plik, użyj --app albo wybierz jedno źródło live (--camera lub --stream).")
    if app_mode and args.input is not None and args.input.suffix.lower() != ".mp4":
        parser.error("Aplikacja odtwarza filmy MP4.")
    reid_path = args.reid_model or (
        Path(__file__).resolve().parent / "models" / "vehicle-reid-0001" / "osnet_ain_x1_0_vehicle_reid.onnx"
    )
    enable_reid = args.vehicle_reid
    if enable_reid is None:
        enable_reid = args.reid_model is not None or (app_mode and reid_path.is_file())
    if enable_reid and (not reid_path.is_file() or reid_path.suffix.lower() != ".onnx"):
        parser.error("Vehicle Re-ID wymaga pliku .onnx. Podaj jego ścieżkę w --reid-model.")
    if enable_reid and not app_mode and not live_mode and args.input.suffix.lower() != ".mp4":
        parser.error("Vehicle Re-ID wymaga filmu lub źródła live.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf musi mieścić się w zakresie od 0 do 1.")
    if not 0 <= args.beacon_conf <= 1 or not 0 < args.beacon_interval <= BEACON_MAX_AGE_S:
        parser.error("--beacon-conf musi wynosić od 0 do 1, a --beacon-interval od ponad 0 do 1 s.")
    if args.beacon_model is not None:
        if args.beacon_model.suffix.lower() != ".xml" or not args.beacon_model.is_file():
            parser.error("--beacon-model wymaga pliku .xml z eksportu OpenVINO YOLO26.")
        if not live_mode and not app_mode and args.input.suffix.lower() != ".mp4":
            parser.error("--beacon-model wymaga filmu lub źródła live.")
    if args.camera is not None and args.camera < 0:
        parser.error("Numer kamery musi być nieujemny.")
    if args.preview and not live_mode:
        parser.error("--preview wymaga źródła live.")
    if args.preview:
        ui_framework = getattr(cv2, "currentUIFramework", None)
        if ui_framework is not None and not ui_framework():
            parser.error("Podgląd wymaga OpenCV z GUI. Tryb live bez --preview wypisuje JSONL.")

    def load_reid():
        return VehicleReID(VehicleAppearanceModel(reid_path, args.reid_device)) if enable_reid else None

    if app_mode:
        from video_app import run_video_app

        def make_detectors():
            # The CPU is faster than an integrated GPU for this small model (~22 ms vs ~50 ms per frame).
            vehicle_detector = VehicleDetector(args.model, args.conf, device=args.device or "CPU")
            model_path = args.beacon_model
            if model_path is None:
                candidate = Path(__file__).resolve().parent / "models" / "weights_openvino_model" / "weights.xml"
                if candidate.is_file():
                    model_path = candidate
            lamp_detector = (
                BeaconDetector(model_path, device=args.beacon_device, confidence=args.beacon_conf)
                if model_path is not None else None
            )
            return vehicle_detector, lamp_detector, load_reid()

        def analyze(capture, detectors, stop, on_frame):
            vehicle_detector, lamp_detector, reid = detectors
            beacons = (
                BeaconSupport(lamp_detector, args.beacon_interval, asynchronous=True)
                if lamp_detector is not None else None
            )
            return process_live(
                capture, vehicle_detector, None, blue_contrast=args.blue_contrast,
                beacons=beacons, reid=reid, stop_event=stop, on_frame=on_frame,
            )

        try:
            run_video_app(args.input, make_detectors, analyze)
            return 0
        except Exception as error:
            print(f"Błąd aplikacji: {error}", file=sys.stderr)
            return 1

    args.device = args.device or "CPU"
    if live_mode:
        try:
            print(f"Ładowanie Mayaku Street ({args.model}, OpenVINO INT8 na {args.device})...", file=sys.stderr, flush=True)
            detector = VehicleDetector(args.model, args.conf, device=args.device)
            reid = load_reid()
            beacon_detector = (
                BeaconDetector(args.beacon_model, device=args.beacon_device, confidence=args.beacon_conf)
                if args.beacon_model is not None else None
            )
            if args.camera is not None:
                capture = cv2.VideoCapture(args.camera)
            else:
                capture = cv2.VideoCapture(args.stream, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ])
            if not capture.isOpened():
                capture.release()
                raise OSError("Nie można otworzyć źródła live.")
            beacons = (
                BeaconSupport(beacon_detector, args.beacon_interval, asynchronous=True)
                if beacon_detector is not None else None
            )
            count = process_live(
                capture, detector, sys.stdout, blue_contrast=args.blue_contrast,
                preview=args.preview, beacons=beacons, reid=reid,
            )
            if not count:
                raise OSError("Źródło live nie dostarczyło żadnej klatki.")
            return 0
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            print(f"Błąd: {error}", file=sys.stderr)
            return 1

    source = args.input.expanduser()
    extension = source.suffix.lower()
    if not source.is_file():
        parser.error(f"Brak pliku: {source}")
    if extension != ".mp4" and extension not in IMAGE_EXTENSIONS:
        parser.error("Podaj zdjęcie (np. JPG, PNG, WebP) lub plik MP4.")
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
        print(f"Ładowanie Mayaku Street ({args.model}, OpenVINO INT8 na {args.device})...", flush=True)
        detector = VehicleDetector(args.model, args.conf, device=args.device)
        reid = load_reid()
        beacons = (
            BeaconSupport(
                BeaconDetector(args.beacon_model, device=args.beacon_device, confidence=args.beacon_conf),
                args.beacon_interval, asynchronous=False,
            )
            if args.beacon_model is not None else None
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        # Windows keeps the files' permissions when they are renamed.
        staging_dir = output_dir / f".kafelki-{uuid4().hex}"
        staging_dir.mkdir()
        staged_media = staging_dir / media_path.name
        staged_data = staging_dir / data_path.name
        try:
            if is_video:
                frame_count = process_video(
                    source, staged_media, staged_data, detector, blue_contrast=args.blue_contrast, beacons=beacons,
                    reid=reid,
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
