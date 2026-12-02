import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np


MIN_SIMILARITY = 0.82
MATCH_MARGIN = 0.08
MAX_ABSENCE_S = 15.0
SAMPLE_INTERVAL_S = 0.5
REFRESH_INTERVAL_S = 1.5
REID_CLASSES = {"car", "emergency vehicle", "truck", "bus"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class VehicleAppearanceModel:
    def __init__(self, path, device="CPU"):
        from openvino import Core, PartialShape

        core = Core()
        model = core.read_model(str(path))
        shape = PartialShape([1, 3, 208, 208])
        if not model.input(0).partial_shape.compatible(shape):
            raise ValueError("Vehicle Re-ID wymaga modelu Open Model Zoo z wejściem [1, 3, 208, 208].")
        model.reshape(shape)
        if tuple(model.output(0).shape) != (1, 512):
            raise ValueError("Vehicle Re-ID wymaga modelu zwracającego 512 cech wyglądu.")
        # On the CPU one thread is enough and leaves the cores to the vehicle detector.
        config = {"INFERENCE_NUM_THREADS": 1} if device == "CPU" else {}
        self.model = core.compile_model(model, device, config)

    def encode(self, frame, box):
        left, top, right, bottom = box
        crop = cv2.resize(frame[top:bottom, left:right], (208, 208), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(crop[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32)
        # OSNet was trained on RGB images normalized with ImageNet statistics.
        tensor /= 255.0
        tensor -= IMAGENET_MEAN
        tensor /= IMAGENET_STD
        vector = self.model(tensor)[0].ravel().copy()
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else None


@dataclass
class Identity:
    last_seen: float
    last_sample: float = -float("inf")
    samples: deque = field(default_factory=lambda: deque(maxlen=4))

    def remember(self, appearance, timestamp):
        if appearance is not None:
            self.samples.append(appearance)
            self.last_sample = timestamp


class VehicleReID:
    def __init__(self, appearance_model):
        self.model = appearance_model
        self.identities = {}
        self.next_id = 1
        self.last_timestamp = 0.0
        self.last_wall_time = time.monotonic()
        self.executor = None
        self.pending = None
        self.begin_source()

    def begin_source(self, *, background=False):
        self.end_source()
        self.offset = self.last_timestamp + (time.monotonic() - self.last_wall_time)
        self.local_ids = {}
        self.previous_view = None
        if background:
            self.executor = ThreadPoolExecutor(max_workers=1)

    def end_source(self):
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)
            self.executor = None
        self.pending = None

    def start_sample(self, frame, vehicle, timestamp, identity=None):
        left, top, right, bottom = vehicle["box_2d"]
        crop = frame[top:bottom, left:right].copy()
        box = (0, 0, right - left, bottom - top)
        future = self.executor.submit(self.model.encode, crop, box)
        self.pending = future, vehicle["track_id"], identity, timestamp

    def collect_sample(self, active_local_ids):
        if self.pending is None or not self.pending[0].done():
            return {}
        future, local, identity, sampled_at = self.pending
        self.pending = None
        sample = future.result()
        if local not in active_local_ids:
            return {}
        if identity is None:
            return {local: sample}
        if self.local_ids.get(local) == identity:
            self.identities[identity].remember(sample, sampled_at)
        return {}

    def is_scene_cut(self, frame):
        view = cv2.blur(cv2.resize(frame, (32, 18)), (3, 3))
        previous, self.previous_view = self.previous_view, view
        if previous is None:
            return False
        difference = cv2.absdiff(previous, view).mean(axis=2)
        return difference.mean() >= 40 and np.mean(difference >= 45) >= 0.35

    def new_identity(self, timestamp):
        identity = self.next_id
        self.next_id += 1
        self.identities[identity] = Identity(timestamp)
        return identity

    def match(self, appearance, candidates, gallery):
        if appearance is None or not candidates:
            return None
        scores = sorted(
            (max(float(sample @ appearance) for sample in entry.samples), identity)
            for identity, entry in gallery.items()
        )
        score, identity = scores[-1]
        if identity not in candidates or score < MIN_SIMILARITY:
            return None
        if len(scores) > 1 and score - scores[-2][0] < MATCH_MARGIN:
            return None
        return identity

    @staticmethod
    def can_sample(vehicle):
        left, top, right, bottom = vehicle["box_2d"]
        return vehicle.get("vehicle_class") in REID_CLASSES and right - left >= 40 and bottom - top >= 32

    def update(self, frame, vehicles, timestamp, active_local_ids):
        timestamp = self.offset + timestamp
        self.last_timestamp = timestamp
        self.last_wall_time = time.monotonic()
        self.local_ids = {local: global_id for local, global_id in self.local_ids.items() if local in active_local_ids}
        reserved = set(self.local_ids.values())
        self.identities = {
            identity: entry for identity, entry in self.identities.items()
            if identity in reserved or timestamp - entry.last_seen <= MAX_ABSENCE_S
        }
        gallery = {identity: entry for identity, entry in self.identities.items() if entry.samples}
        candidates = set(gallery) - reserved
        completed = self.collect_sample(active_local_ids)

        # Bound the extra CPU work even when several vehicles enter at once.
        can_encode = True
        for vehicle in vehicles:
            local = vehicle["track_id"]
            vehicle["local_track_id"] = local
            vehicle["reidentified"] = False
            if local in self.local_ids:
                continue
            sample = None
            if candidates and self.can_sample(vehicle):
                if self.executor is not None:
                    if local not in completed:
                        if self.pending is None:
                            self.start_sample(frame, vehicle, timestamp)
                        continue
                    sample = completed[local]
                else:
                    if not can_encode:
                        continue
                    sample = self.model.encode(frame, vehicle["box_2d"])
                    can_encode = False
            identity = self.match(sample, candidates, gallery)
            if identity is None:
                identity = self.new_identity(timestamp)
            else:
                candidates.remove(identity)
                vehicle["reidentified"] = True
            self.local_ids[local] = identity
            self.identities[identity].remember(sample, timestamp)

        to_sample = []
        for vehicle in vehicles:
            identity = self.local_ids.get(vehicle["track_id"])
            if identity is None:
                continue
            entry = self.identities[identity]
            entry.last_seen = timestamp
            interval = REFRESH_INTERVAL_S if len(entry.samples) == entry.samples.maxlen else SAMPLE_INTERVAL_S
            if self.can_sample(vehicle) and timestamp - entry.last_sample >= interval:
                to_sample.append((entry, vehicle))

        if can_encode and self.pending is None and to_sample:
            entry, vehicle = min(to_sample, key=lambda item: item[0].last_sample)
            if self.executor is None:
                entry.remember(self.model.encode(frame, vehicle["box_2d"]), timestamp)
            else:
                self.start_sample(frame, vehicle, timestamp, self.local_ids[vehicle["track_id"]])

        for vehicle in vehicles:
            vehicle["track_id"] = self.local_ids.get(vehicle["local_track_id"])
