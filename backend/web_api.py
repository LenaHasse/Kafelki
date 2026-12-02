"""Serwer strony www: analiza MP4 na żywo w przeglądarce.

Uruchamianie: `wykryj.cmd --app` / `./wykryj.sh --app` (ten serwer + gotowa strona
na http://127.0.0.1:8000) albo `python web_api.py` (samo API, np. dla `npm run dev`).
W Dockerze serwer działa przez Gunicorn, a stronę podaje Nginx.
"""
import json
import os
import shutil
import subprocess
import sys
import webbrowser
from collections import deque
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread, Timer
from time import monotonic, perf_counter
from urllib.parse import unquote
from uuid import uuid4

import cv2
from flask import Flask, Response, request, send_from_directory, url_for
from werkzeug.exceptions import HTTPException

from beacon_detector import BeaconDetector
from detect_vehicles import DEFAULT_BEACON_MODEL, BeaconSupport, VehicleDetector, process_live, process_video
from paced_video import PacedVideo


app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
results = TemporaryDirectory(prefix="kafelki-web-")
# The detectors run one video at a time: OpenVINO models are not shared between threads.
analysis_lock = Lock()
JPEG_QUALITY = 80
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
FRONTEND_DIST = FRONTEND / "dist"

# Defaults come from environment variables (Docker, .env); `--app` overrides them through configure().
SETTINGS = {
    "model": os.environ.get("KAFELKI_MODEL", "nano"),
    "confidence": float(os.environ.get("KAFELKI_CONF", "0.4")),
    "device": os.environ.get("KAFELKI_DEVICE", "CPU").upper(),
    "beacon_model": DEFAULT_BEACON_MODEL if DEFAULT_BEACON_MODEL.is_file() else None,
    "beacon_device": os.environ.get("KAFELKI_BEACON_DEVICE", "CPU").upper(),
    "beacon_confidence": 0.25,
    "beacon_interval": 0.4,
    "blue_contrast": True,
}


def configure(**changes):
    unknown = set(changes) - set(SETTINGS)
    if unknown:
        raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
    SETTINGS.update(changes)
    vehicle_detector.cache_clear()
    live_detectors.cache_clear()


@cache
def vehicle_detector():
    return VehicleDetector(SETTINGS["model"], SETTINGS["confidence"], device=SETTINGS["device"])


@cache
def live_detectors():
    """The vehicle detector and, when its file exists, the beacon model."""
    lamps = None
    if SETTINGS["beacon_model"] is not None:
        lamps = BeaconDetector(SETTINGS["beacon_model"], device=SETTINGS["beacon_device"],
                               confidence=SETTINGS["beacon_confidence"])
    return vehicle_detector(), lamps


def vehicle_summary(vehicle):
    return {
        "vehicle_class": vehicle.get("vehicle_class"),
        "confidence": vehicle["confidence"],
        "box_2d": vehicle["box_2d"],
        "emergency_lights_active": vehicle.get("emergency_lights_active", False),
        "emergency_light_colors": vehicle.get("emergency_light_colors", []),
        "alert_latency_s": vehicle.get("alert_latency_s"),
    }


class LiveSession:
    """Plays an MP4 at its own frame rate and analyses it as it goes.

    The newest annotated frame goes to `/stream` as MJPEG; `/state` reports the
    statistics of that frame. When analysis falls behind, older frames are skipped.
    """

    def __init__(self, directory, name):
        self.id = directory.name
        self.name = name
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
        self.alert_latencies = []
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
                detector, lamps = live_detectors()
                try:
                    capture = PacedVideo(self.source, self.stop, self.paused)
                except OSError:
                    raise ValueError("The detector could not read this MP4.") from None
                self.video_fps = capture.fps
                beacons = (
                    BeaconSupport(lamps, SETTINGS["beacon_interval"], asynchronous=True) if lamps else None
                )
                self.set_status("paused" if self.paused.is_set() else "running")
                processed = process_live(
                    capture, detector, blue_contrast=SETTINGS["blue_contrast"], beacons=beacons,
                    stop_event=self.stop, on_frame=self.on_frame,
                    include_frame_details=True, emergency_only=True,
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
            # The directory holds only the MP4; the capture has released it by now.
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
        # From the first flash on screen to this result: the flashes needed for the alert
        # plus the time this frame took to process.
        for vehicle in summary["vehicles"]:
            if vehicle["alert_latency_s"] is not None:
                total = vehicle["alert_latency_s"] + record["processing_latency_ms"] / 1000
                self.alert_latencies.append(round(total, 3))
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
            latencies = list(self.alert_latencies)
            return {
                "id": self.id,
                "name": self.name,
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
                "alerts": len(latencies),
                "alert_latency_s": latencies[-1] if latencies else None,
                "alert_latency_avg_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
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


def new_session(name):
    directory = Path(results.name) / f"live-{uuid4().hex}"
    directory.mkdir()
    return LiveSession(directory, name)


def begin_session(session):
    """One video plays at a time: a new one replaces the previous one."""
    with live_sessions_lock:
        previous = list(live_sessions.values())
        live_sessions.clear()
        live_sessions[session.id] = session
    for old in previous:
        old.cancel()
    session.start()


def session_info(session):
    return {"id": session.id, "name": session.name,
            "stream_url": url_for("live_stream", session_id=session.id)}


@app.errorhandler(413)
def upload_too_large(_error):
    return {"error": "The MP4 exceeds the 512 MiB upload limit."}, 413


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": SETTINGS["model"],
        "devices": {"vehicles": SETTINGS["device"],
                    "beacons": SETTINGS["beacon_device"] if SETTINGS["beacon_model"] else None},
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
                    blue_contrast=SETTINGS["blue_contrast"], include_frame_details=True, emergency_only=True,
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

    session = new_session(unquote(request.headers.get("X-Filename", "")) or "video.mp4")
    with session.source.open("wb") as upload:
        shutil.copyfileobj(request.stream, upload)
    if session.source.stat().st_size == 0:
        shutil.rmtree(session.directory)
        return {"error": "The uploaded MP4 is empty."}, 400
    begin_session(session)
    return session_info(session), 201


@app.get("/api/live/current")
def current_live():
    """The analysis already running, e.g. one started with `--app film.mp4`, so the page can show it."""
    with live_sessions_lock:
        session = next(iter(live_sessions.values()), None)
    return {"session": session_info(session) if session else None}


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
    return {
        "pipeline_fps": state["pipeline_fps"],
        "video_fps": state["video_fps"],
        "alert_latency_avg_s": state["alert_latency_avg_s"],
        "frames": session.records,
    }


@app.get("/")
@app.get("/<path:path>")
def frontend(path="index.html"):
    """The built page (frontend/dist), so `--app` needs no separate web server."""
    if path.startswith("api/"):
        return {"error": "Not found."}, 404
    if not (FRONTEND_DIST / "index.html").is_file():
        return {"error": "The page is not built. Run `npm run build` in frontend/ or start with --app."}, 404
    if not (FRONTEND_DIST / path).is_file():
        path = "index.html"
    return send_from_directory(FRONTEND_DIST, path)


def find_npm():
    npm = shutil.which("npm")
    if npm is None and sys.platform == "win32":
        candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / "npm.cmd"
        npm = str(candidate) if candidate.is_file() else None
    return npm


def build_frontend():
    """Builds frontend/dist when it is missing or older than the page's sources."""
    built = FRONTEND_DIST / "index.html"
    sources = [FRONTEND / "index.html", FRONTEND / "package.json", FRONTEND / "vite.config.js",
               *(FRONTEND / "src").rglob("*"), *(FRONTEND / "public").rglob("*")]
    newest = max((source.stat().st_mtime for source in sources if source.is_file()), default=0)
    if built.is_file() and built.stat().st_mtime >= newest:
        return
    npm = find_npm()
    if npm is None:
        if built.is_file():
            print("Uwaga: brak Node.js, używam wcześniej zbudowanej strony.", file=sys.stderr)
            return
        raise RuntimeError("Strona nie jest zbudowana, a do jej zbudowania potrzebny jest Node.js (npm).")
    print("Buduję stronę (frontend)...", flush=True)
    if not (FRONTEND / "node_modules").is_dir():
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


def serve_app(*, port=8000, video=None, open_browser=True):
    """`detect_vehicles.py --app`: the page and the API on one port, optionally starting a video."""
    try:
        build_frontend()
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Nie udało się zbudować strony ({error}).") from None
    if video is not None:
        session = new_session(Path(video).name)
        shutil.copyfile(video, session.source)
        begin_session(session)
    url = f"http://127.0.0.1:{port}/"
    print(f"Strona: {url}  (Ctrl+C kończy)", flush=True)
    if open_browser:
        Timer(1.5, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=port, threaded=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=True)
