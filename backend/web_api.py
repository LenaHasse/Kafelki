import json
import os
import shutil
from collections import deque
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import monotonic, perf_counter
from uuid import uuid4

import cv2
from flask import Flask, Response, request, send_from_directory, url_for
from werkzeug.exceptions import HTTPException

from beacon_detector import BeaconDetector
from detect_vehicles import BeaconSupport, VehicleDetector, process_live, process_video
from vehicle_reid import VehicleAppearanceModel, VehicleReID
from video_app import PacedVideo


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
results = TemporaryDirectory(prefix="kafelki-web-")
# The detectors run one video at a time: OpenVINO models are not shared between threads.
analysis_lock = Lock()
MODELS = Path(__file__).resolve().parent / "models"
BEACON_MODEL = MODELS / "weights_openvino_model" / "weights.xml"
REID_MODEL = MODELS / "vehicle-reid-0001" / "osnet_ain_x1_0_vehicle_reid.onnx"
BEACON_INTERVAL_S = 0.4
JPEG_QUALITY = 80
# OpenVINO devices for each model (CPU, GPU or NPU). `diagnose.py` measures which is fastest.
VEHICLE_DEVICE = os.environ.get("KAFELKI_DEVICE", "CPU")
BEACON_DEVICE = os.environ.get("KAFELKI_BEACON_DEVICE", "CPU")
REID_DEVICE = os.environ.get("KAFELKI_REID_DEVICE", "CPU")


@cache
def vehicle_detector():
    return VehicleDetector("nano", 0.4, device=VEHICLE_DEVICE)


@cache
def live_detectors():
    """The same models as `detect_vehicles.py --app`; the optional ones load when their files exist."""
    lamps = (
        BeaconDetector(BEACON_MODEL, device=BEACON_DEVICE, confidence=0.25) if BEACON_MODEL.is_file() else None
    )
    reid = VehicleReID(VehicleAppearanceModel(REID_MODEL, REID_DEVICE)) if REID_MODEL.is_file() else None
    return vehicle_detector(), lamps, reid


def vehicle_summary(vehicle):
    return {
        "track_id": vehicle.get("track_id"),
        "vehicle_class": vehicle.get("vehicle_class"),
        "confidence": vehicle["confidence"],
        "box_2d": vehicle["box_2d"],
        "emergency_lights_active": vehicle.get("emergency_lights_active", False),
        "emergency_light_colors": vehicle.get("emergency_light_colors", []),
    }


class LiveSession:
    """Plays an uploaded MP4 at its own frame rate and analyses it like the desktop app.

    The newest annotated frame goes to `/stream` as MJPEG; `/state` reports the
    statistics of that frame. When analysis falls behind, older frames are skipped.
    """

    def __init__(self, directory):
        self.id = directory.name
        self.directory = directory
        self.source = directory / "source.mp4"
        self.stop = Event()
        self.paused = Event()
        self.cancelled = False
        self.changed = Condition()
        self.frame = None
        self.frame_number = 0
        self.record = None
        self.records = []
        self.shown_at = deque()
        self.pipeline_fps = 0.0
        self.video_fps = None
        self.status = "loading"
        self.error = None
        self.done = False

    def start(self):
        Thread(target=self.run, name=f"live-{self.id}", daemon=True).start()

    def run(self):
        try:
            with analysis_lock:
                if self.stop.is_set():
                    return
                detector, lamps, reid = live_detectors()
                try:
                    capture = PacedVideo(self.source, self.stop, self.paused)
                except OSError:
                    raise ValueError("The detector could not read this MP4.") from None
                self.video_fps = capture.fps
                beacons = BeaconSupport(lamps, BEACON_INTERVAL_S, asynchronous=True) if lamps else None
                self.set_status("paused" if self.paused.is_set() else "running")
                processed = process_live(
                    capture, detector, None, blue_contrast=True, beacons=beacons, reid=reid,
                    stop_event=self.stop, on_frame=self.on_frame,
                    include_frame_details=True, emergency_only=True, overlay=False,
                )
            if not processed and not self.cancelled:
                raise ValueError("The detector could not read this MP4.")
            self.set_status("stopped" if self.cancelled else "finished")
        except ValueError as error:
            self.set_status("error", str(error))
        except Exception:
            app.logger.exception("Live analysis failed")
            self.set_status("error", "The backend could not analyze the video. Check the backend logs.")
        finally:
            # The directory holds only the uploaded MP4; the capture has released it by now.
            shutil.rmtree(self.directory, ignore_errors=True)
            with self.changed:
                self.done = True
                self.changed.notify_all()

    def set_status(self, status, error=None):
        with self.changed:
            self.status, self.error = status, error
            self.changed.notify_all()

    def on_frame(self, frame, record):
        now = monotonic()
        self.shown_at.append(now)
        while now - self.shown_at[0] > 1.0:
            self.shown_at.popleft()
        span = now - self.shown_at[0]
        summary = {
            "frame_index": record["frame_index"],
            "timestamp_s": record["timestamp_s"],
            "skipped_frames": record["skipped_frames"],
            "processing_latency_ms": record["processing_latency_ms"],
            "emergency_active": record["emergency_active"],
            "vehicles": [vehicle_summary(vehicle) for vehicle in record["vehicles"]],
        }
        self.records.append(summary)
        with self.changed:
            # `frame` is a fresh array for every capture, so keeping a reference is safe.
            self.frame = frame
            self.frame_number += 1
            self.record = summary
            self.pipeline_fps = (len(self.shown_at) - 1) / span if span > 0 else 0.0
            self.changed.notify_all()

    def cancel(self):
        self.cancelled = True
        self.paused.clear()
        self.stop.set()

    def state(self):
        with self.changed:
            record = self.record
            vehicles = record["vehicles"] if record else []
            return {
                "id": self.id,
                "status": "paused" if self.status == "running" and self.paused.is_set() else self.status,
                "error": self.error,
                "pipeline_fps": round(self.pipeline_fps, 1),
                "video_fps": self.video_fps,
                "frames_analyzed": len(self.records),
                "timestamp_s": record["timestamp_s"] if record else None,
                "skipped_frames": record["skipped_frames"] if record else None,
                "processing_latency_ms": record["processing_latency_ms"] if record else None,
                "vehicles": len(vehicles),
                "active_vehicles": sum(vehicle["emergency_lights_active"] for vehicle in vehicles),
                "emergency_active": bool(record and record["emergency_active"]),
            }

    def mjpeg(self):
        sent = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.frame_number != sent or self.done, timeout=5)
                if self.frame_number == sent:
                    if self.done:
                        return
                    continue
                frame, sent = self.frame, self.frame_number
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                data = jpeg.tobytes()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")


live_sessions = {}
live_sessions_lock = Lock()


def live_session(session_id):
    with live_sessions_lock:
        session = live_sessions.get(session_id)
    if session is None:
        return None, ({"error": "This live analysis no longer exists. Upload the MP4 again."}, 404)
    return session, None


@app.errorhandler(413)
def upload_too_large(_error):
    return {"error": "The MP4 exceeds the 512 MiB upload limit."}, 413


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "devices": {"vehicles": VEHICLE_DEVICE, "beacons": BEACON_DEVICE, "reid": REID_DEVICE},
    }


@app.post("/api/analyses")
def analyze_video():
    if request.mimetype != "video/mp4":
        return {"error": "Upload an MP4 video."}, 415

    analysis_id = uuid4()
    directory = Path(results.name) / analysis_id.hex
    directory.mkdir()
    source = directory / "source.mp4"
    completed = False
    try:
        with source.open("wb") as upload:
            shutil.copyfileobj(request.stream, upload)
        if source.stat().st_size == 0:
            return {"error": "The uploaded MP4 is empty."}, 400

        data_path = directory / "detections.jsonl"
        with analysis_lock:
            detector = vehicle_detector()
            started = perf_counter()
            try:
                frame_count = process_video(
                    source, directory / "annotated.mp4", data_path, detector,
                    blue_contrast=True, include_frame_details=True, emergency_only=True,
                )
            except ValueError:
                return {"error": "The detector could not read this MP4."}, 422
            pipeline_fps = frame_count / (perf_counter() - started)

        with data_path.open(encoding="utf-8") as records:
            frames = [json.loads(line) for line in records]
        response = {
            "pipeline_fps": pipeline_fps,
            "video_url": url_for("annotated_video", analysis_id=analysis_id),
            "frames": frames,
        }
        source.unlink()
        data_path.unlink()
        completed = True
        return response, 201
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("Video analysis failed")
        return {"error": "The backend could not analyze the video. Check the backend logs."}, 500
    finally:
        if not completed:
            shutil.rmtree(directory)


@app.get("/api/analyses/<uuid:analysis_id>/video")
def annotated_video(analysis_id):
    return send_from_directory(Path(results.name) / analysis_id.hex, "annotated.mp4", mimetype="video/mp4")


@app.post("/api/live")
def start_live():
    if request.mimetype != "video/mp4":
        return {"error": "Upload an MP4 video."}, 415

    directory = Path(results.name) / f"live-{uuid4().hex}"
    directory.mkdir()
    session = LiveSession(directory)
    with session.source.open("wb") as upload:
        shutil.copyfileobj(request.stream, upload)
    if session.source.stat().st_size == 0:
        shutil.rmtree(directory)
        return {"error": "The uploaded MP4 is empty."}, 400

    # One video plays at a time, as in the desktop app: a new upload replaces the previous one.
    with live_sessions_lock:
        previous = list(live_sessions.values())
        live_sessions.clear()
        live_sessions[session.id] = session
    for old in previous:
        old.cancel()
    session.start()
    return {"id": session.id, "stream_url": url_for("live_stream", session_id=session.id)}, 201


@app.get("/api/live/<session_id>/stream")
def live_stream(session_id):
    session, error = live_session(session_id)
    if error:
        return error
    return Response(
        session.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/api/live/<session_id>/state")
def live_state(session_id):
    session, error = live_session(session_id)
    return error or session.state()


@app.post("/api/live/<session_id>/<action>")
def control_live(session_id, action):
    session, error = live_session(session_id)
    if error:
        return error
    if action == "pause":
        session.paused.set()
    elif action == "resume":
        session.paused.clear()
    elif action == "stop":
        session.cancel()
    else:
        return {"error": f"Unknown action: {action}"}, 404
    return session.state()


@app.get("/api/live/<session_id>/records")
def live_records(session_id):
    session, error = live_session(session_id)
    if error:
        return error
    state = session.state()
    return {"pipeline_fps": state["pipeline_fps"], "video_fps": state["video_fps"], "frames": session.records}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=True)
