import json
import shutil
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

from flask import Flask, request, send_from_directory, url_for
from werkzeug.exceptions import HTTPException

from detect_vehicles import VehicleDetector, process_video


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
results = TemporaryDirectory(prefix="kafelki-web-")
analysis_lock = Lock()


@cache
def vehicle_detector():
    return VehicleDetector("nano", 0.4, device="CPU")


@app.errorhandler(413)
def upload_too_large(_error):
    return {"error": "The MP4 exceeds the 512 MiB upload limit."}, 413


@app.get("/api/health")
def health():
    return {"status": "ok"}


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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
