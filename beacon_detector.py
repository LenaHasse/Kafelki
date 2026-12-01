from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BeaconDetection:
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int


class BeaconDetector:
    """Run an end-to-end YOLO26 detection export with OpenVINO."""

    def __init__(self, path, *, device, confidence):
        from openvino import Core

        self.model = Core().compile_model(str(path), device)
        input_shape = tuple(self.model.input(0).shape)
        output_shape = tuple(self.model.output(0).shape)
        if input_shape[:2] != (1, 3) or len(input_shape) != 4:
            raise ValueError("Model kogutów wymaga statycznego wejścia OpenVINO [1, 3, H, W].")
        if len(output_shape) != 3 or output_shape[0] != 1 or output_shape[-1] != 6:
            raise ValueError("Model kogutów wymaga eksportu YOLO26 end-to-end z wyjściem [1, N, 6].")
        self.height, self.width = input_shape[2:]
        self.confidence = confidence

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        left, top = (self.width - resized_width) // 2, (self.height - resized_height) // 2
        image = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        image[top:top + resized_height, left:left + resized_width] = resized
        tensor = np.ascontiguousarray(image[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32)
        tensor /= 255.0
        rows = self.model(tensor)[0][0]
        detections = []
        for x1, y1, x2, y2, score, label in rows[rows[:, 4] >= self.confidence]:
            x1, x2 = max(0.0, (float(x1) - left) / scale), min(width, (float(x2) - left) / scale)
            y1, y2 = max(0.0, (float(y1) - top) / scale), min(height, (float(y2) - top) / scale)
            if x1 < x2 and y1 < y2:
                detections.append(BeaconDetection((x1, y1, x2, y2), float(score), int(label)))
        return detections
