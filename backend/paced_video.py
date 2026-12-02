"""Odtwarzanie MP4 w tempie filmu dla analizy na żywo na stronie www."""
import math
import time

import cv2


class PacedVideo:
    """Gives frames at the video's own frame rate, like a camera, and can pause.

    `process_live` reads it from a separate thread and analyses only the newest frame.
    """

    def __init__(self, path, stop, paused):
        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.capture.isOpened() or not math.isfinite(self.fps) or self.fps <= 0:
            self.capture.release()
            raise OSError(f"Nie można otworzyć filmu: {path.name}")
        self.stop = stop
        self.paused = paused
        self.index = 0
        self.timestamp_s = 0.0
        self.origin = None

    def read(self):
        if self.origin is None:
            self.origin = time.monotonic()
        timestamp = self.index / self.fps
        while not self.stop.is_set():
            if self.paused.is_set():
                pause_start = time.monotonic()
                while self.paused.is_set() and not self.stop.wait(0.02):
                    pass
                self.origin += time.monotonic() - pause_start
                continue
            remaining = self.origin + timestamp - time.monotonic()
            if remaining <= 0:
                ok, frame = self.capture.read()
                if ok:
                    self.timestamp_s = timestamp
                    self.index += 1
                return ok, frame
            self.stop.wait(min(remaining, 0.02))
        return False, None

    def release(self):
        self.capture.release()
