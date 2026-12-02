"""Kafelki logic as a DL Streamer `gvapython` stage.

DL Streamer decodes the video and runs the beacon model (`gvadetect`, YOLO26) on the
GPU, NPU or CPU. This stage takes the lamps `gvadetect` found, runs the Mayaku vehicle
detector and the emergency light tracker from `detect_vehicles.py`, draws the result
into the frame and writes one JSON record per frame.

The Mayaku detector stays in Python: its decoding of the network outputs is custom,
so `gvadetect` cannot run it without a dedicated post-processing converter.
"""
import json
import os
import site
import sys
from pathlib import Path

# gvapython runs inside the system Python of the image and loads this module without
# `__file__`; dlstreamer_pipeline.py passes the app folder. Add it and the venv packages.
APP_DIR = os.environ.get("KAFELKI_APP_DIR") or str(Path(globals().get("__file__", "/app/x")).resolve().parent)
sys.path.insert(0, APP_DIR)
if os.environ.get("VIRTUAL_ENV"):
    site.addsitedir(str(Path(os.environ["VIRTUAL_ENV"]) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"))

import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from beacon_detector import BeaconDetection  # noqa: E402
from detect_vehicles import (  # noqa: E402
    BeaconSupport, EmergencyLightTracker, VehicleDetector, annotate, create_output_json,
)


class FrameBeacons:
    """Hands the lamps `gvadetect` attached to the current frame to `BeaconSupport`.

    `gvadetect` runs only every `inference-interval` frames; on the others the list is
    empty, and `BeaconSupport` keeps recent lamps for up to a second on its own.
    """

    def __init__(self):
        self.current = []

    def detect(self, _frame):
        return self.current


class EmergencyAnalysis:
    def __init__(self, device="CPU", output=None, confidence=0.4):
        self.detector = VehicleDetector("nano", confidence, device=device)
        self.beacons = FrameBeacons()
        support = BeaconSupport(self.beacons, 0.0, asynchronous=False)
        self.tracker = EmergencyLightTracker(blue_contrast=True, beacons=support)
        self.output = open(output, "w", encoding="utf-8") if output else None
        self.index = 0
        self.emergency_frames = 0

    def process_frame(self, frame):
        info = frame.video_info()
        fps = info.fps_n / info.fps_d if info.fps_n and info.fps_d else 30.0
        timestamp = self.index / fps

        lamps = []
        for region in list(frame.regions()):
            x, y, w, h = region.rect()
            box = (float(x), float(y), float(x + w), float(y + h))
            lamps.append(BeaconDetection(box, float(region.confidence()), region.label_id()))
            # Our own drawing marks the lamps that belong to vehicles; drop the raw regions.
            frame.remove_region(region)
        self.beacons.current = lamps

        with frame.data(Gst.MapFlags.READ | Gst.MapFlags.WRITE) as image:
            vehicles = self.detector.detect(image)
            self.tracker.update(image, vehicles, timestamp)
            annotate(image, vehicles)

        record = {"frame_index": self.index, "timestamp_s": round(timestamp, 6), **create_output_json(vehicles)}
        self.emergency_frames += record["emergency_active"]
        if self.output:
            self.output.write(json.dumps(record) + "\n")
        self.index += 1
        return True

    def __del__(self):
        if getattr(self, "output", None):
            self.output.close()
