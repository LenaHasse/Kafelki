import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


MODELS = {"nano": "mayaku-n-det-street", "medium": "mayaku-m-det-street"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VEHICLE_CLASSES = {
    "bicycle", "bus", "car", "construction vehicle", "e-scooter",
    "emergency vehicle", "motorcycle", "three-wheeler", "trailer", "train", "truck",
}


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
            index for index, name in enumerate(self.predict.class_names)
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
            if int(label) not in self.vehicle_labels:
                continue
            x1, y1, x2, y2 = box.tolist()
            left = max(0, math.floor(x1))
            top = max(0, math.floor(y1))
            right = min(width, math.ceil(x2))
            bottom = min(height, math.ceil(y2))
            if right > left and bottom > top:
                vehicles.append({
                    "label": "vehicle",
                    "confidence": round(float(score), 6),
                    "box_2d": [left, top, right, bottom],
                })
        return vehicles


def annotate(frame, vehicles):
    color = (0, 220, 100)
    for vehicle in vehicles:
        left, top, right, bottom = vehicle["box_2d"]
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
        cv2.putText(
            frame, f"vehicle {vehicle['confidence']:.2f}", (left, max(16, top - 5)),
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


def process_video(source, media_path, data_path, detector):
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

        frame_index = 0
        with (
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
            data_path.open("w", encoding="utf-8") as data_file,
        ):
            while ok:
                if frame.shape[:2] != (height, width):
                    raise ValueError("Rozdzielczość klatek zmienia się w trakcie filmu.")
                vehicles = detector.detect(frame)
                annotate(frame, vehicles)
                encoder.stdin.write(frame.tobytes())
                record = {
                    "frame_index": frame_index,
                    "timestamp_s": round(frame_index / fps, 6),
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
        with TemporaryDirectory(dir=output_dir) as temporary_dir:
            staged_media = Path(temporary_dir) / media_path.name
            staged_data = Path(temporary_dir) / data_path.name
            process = process_video if is_video else process_image
            frame_count = process(source, staged_media, staged_data, detector)
            staged_media.rename(media_path)
            staged_data.rename(data_path)
    except Exception as error:
        print(f"Błąd: {error}", file=sys.stderr)
        return 1

    print(f"Przetworzono {frame_count} kl.\nPodgląd: {media_path}\nDetekcje: {data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
