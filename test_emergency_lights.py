import io
import json
import unittest
from threading import Event
from unittest.mock import patch

import numpy as np

from beacon_detector import BeaconDetection
from detect_vehicles import BeaconSupport, EmergencyLightTracker, annotate, process_live, red_roof_levels


class EmergencyLightTrackerTest(unittest.TestCase):
    def test_pink_rectangles_mark_model_beacon_and_visible_flash(self):
        frame = np.zeros((90, 170, 3), dtype=np.uint8)
        frame[26:32, 112:120] = (255, 40, 0)
        vehicles = [
            {"box_2d": [10, 30, 70, 80], "confidence": 0.9, "track_id": 1,
             "beacon": {"box_2d": [26, 22, 47, 28]}},
            {"box_2d": [90, 30, 150, 80], "track_id": 2, "emergency_lights_active": True,
             "emergency_light_colors": ["blue"]},
        ]
        annotate(frame, vehicles)
        pink = np.all(frame == (185, 55, 255), axis=2)
        self.assertTrue(pink[22, 26])
        self.assertTrue(pink[24:34, 109:122].any())

    def draw_json_overlay(frame, record):
        emergency = record["emergency_active"]
        vehicles = record["vehicles"]

        color = (0, 0, 255) if emergency else (0, 220, 100)

        lines = [
            f"Emergency active: {'YES' if emergency else 'NO'}",
            f"Vehicles detected: {len(vehicles)}",
        ]

        for i, vehicle in enumerate(vehicles):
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

    def test_beacon_confirmation_belongs_to_one_vehicle_and_expires(self):
        lamp = BeaconDetection((44, 35, 54, 41), 0.9, 3)
        vehicle_boxes = [(10, [20, 38, 78, 91]), (11, [45, 37, 103, 90])]
        scanner = BeaconSupport(None, 0.4, asynchronous=False)
        scanner.remember([lamp], vehicle_boxes, 0.0)
        scanner.next_scan = 2.0

        def detect_vehicles():
            return [
                {"track_id": track_id, "box_2d": box, "emergency_lights_active": active,
                 "emergency_light_colors": ["blue"] if active else []}
                for (track_id, box), active in zip(vehicle_boxes, (False, True), strict=True)
            ]

        for index in range(7):
            vehicles = detect_vehicles()
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            if index in (1, 3, 5):
                frame[38:41, 44:54] = (255, 40, 0)
            scanner.update(frame, vehicles, index * 0.1)
            self.assertEqual(vehicles[0]["beacon"]["class_id"], 3)
            self.assertIsNone(vehicles[1]["beacon"])
            self.assertEqual([v["emergency_lights_active"] for v in vehicles], [index >= 5, True])

        vehicles = detect_vehicles()
        scanner.update(frame, vehicles, 1.01)
        self.assertTrue(all(v["beacon"] is None for v in vehicles))

    def test_live_processing_replaces_waiting_frames_with_the_latest(self):
        detecting = Event()
        source_ended = Event()

        class Capture:
            next_index = 0

            def read(self):
                index = self.next_index
                self.next_index += 1
                if index == 1:
                    detecting.wait(timeout=2)
                if index == 4:
                    source_ended.set()
                    return False, None
                return True, index

            def release(self):
                pass

        class Detector:
            def detect(self, frame):
                if frame == 0:
                    detecting.set()
                    source_ended.wait(timeout=2)
                return []

        output = io.StringIO()
        count = process_live(Capture(), Detector(), output, blue_contrast=True)
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(count, 2)
        self.assertEqual([r["frame_index"] for r in records], [0, 3])
        self.assertEqual([r["skipped_frames"] for r in records], [0, 2])

    @patch("detect_vehicles.FLASH_MIN_PULSES", 3)
    def test_only_repeated_blue_flashes_activate_the_matching_track(self):
        tracker = EmergencyLightTracker()
        for index in range(100):
            frame = np.zeros((120, 500, 3), dtype=np.uint8)
            vehicles = []
            flashing = any(start <= index < start + 5 for start in (4, 14, 24))
            for slot in range(5):
                left = 20 + index // 5 + slot * 90
                vehicles.append({"box_2d": [left, 38, left + 58, 91]})
                spot = frame[33:41, left + 11:left + 20]
                if slot == 0 and flashing:
                    spot[:] = (255, 40, 0)
                elif slot == 1:
                    # Encoding and exposure can dim a steady light without turning it off.
                    spot[:] = (255 if flashing else 205, 40, 0)
                elif slot == 2 and flashing:
                    spot[:] = (0, 170, 255)
                elif slot == 3 and 4 <= index < 9:
                    spot[:] = (255, 40, 0)
                elif slot == 4:
                    frame[38:91, left:left + 58] = (168, 45, 0)
                    if flashing:
                        frame[58:66, left + 11:left + 20] = (255, 40, 0)

            ordered = vehicles[::-1] if index % 2 else vehicles
            tracker.update(frame, ordered, index / 20)
            with self.subTest(frame=index):
                self.assertEqual([vehicle["track_id"] for vehicle in vehicles], [1, 2, 3, 4, 5])
                self.assertEqual(
                    [vehicle["emergency_lights_active"] for vehicle in vehicles],
                    [25 <= index < 65, False, False, False, False],
                )

    @patch("detect_vehicles.FLASH_MIN_PULSES", 2)
    def test_dim_blue_tint_does_not_hold_the_light_on_between_flashes(self):
        tracker = EmergencyLightTracker()
        vehicle = {"box_2d": [20, 38, 78, 91]}
        for index in range(20):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            flashing = 4 <= index < 8 or 14 <= index < 18
            frame[33:36, 31:36] = (255 if flashing else 170, 40, 0)
            tracker.update(frame, [vehicle], index / 20)
            self.assertEqual(vehicle["emergency_light_colors"], ["blue"] if index >= 15 else [])

    @patch("detect_vehicles.FLASH_MIN_PULSES", 2)
    def test_ignores_blue_and_red_flashes_below_the_roof_band(self):
        tracker = EmergencyLightTracker()
        vehicle = {"box_2d": [20, 38, 78, 91], "vehicle_class": "car"}
        for index in range(25):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            if 4 <= index < 8 or 14 <= index < 18:
                frame[50:54, 43:49] = (255, 40, 0)
                frame[50:54, 28:34] = (120, 85, 220)
                frame[50:54, 62:68] = (120, 85, 220)
            tracker.update(frame, [vehicle], index / 20)
            self.assertEqual(vehicle["emergency_light_colors"], [])

    def test_track_expires_after_a_longer_gap(self):
        tracker = EmergencyLightTracker()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        vehicle = {"box_2d": [20, 38, 78, 91]}
        tracker.update(frame, [vehicle], 0.0)
        tracker.update(frame, [], 0.1)
        tracker.update(frame, [vehicle], 0.2)
        self.assertEqual(vehicle["track_id"], 1)
        tracker.update(frame, [vehicle], 0.7)
        self.assertEqual(vehicle["track_id"], 2)

    def test_overlapping_labels_for_one_vehicle_keep_one_track(self):
        tracker = EmergencyLightTracker()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        car = {"box_2d": [20, 38, 78, 91], "vehicle_class": "car", "confidence": 0.8}
        emergency = {"box_2d": [21, 39, 78, 91], "vehicle_class": "emergency vehicle", "confidence": 0.9}
        neighbor = {"box_2d": [57, 38, 115, 91], "vehicle_class": "car", "confidence": 0.7}
        vehicles = [car, emergency, neighbor]

        tracker.update(frame, vehicles, 0.0)
        self.assertEqual(vehicles, [emergency, neighbor])
        first_id = emergency["track_id"]

        car["confidence"] = 0.95
        vehicles = [car, emergency, neighbor]
        tracker.update(frame, vehicles, 0.05)
        self.assertEqual(vehicles, [car, neighbor])
        self.assertEqual(car["track_id"], first_id)

    def test_blue_contrast_requires_three_pulses_above_the_roof(self):
        tracker = EmergencyLightTracker(blue_contrast=True)
        vehicles = [{"box_2d": [left, 38, left + 58, 91]} for left in (20, 100, 180)]
        for index in range(28):
            frame = np.zeros((120, 260, 3), dtype=np.uint8)
            frame[32:36, 112:117] = (255, 40, 0)
            if any(start <= index < start + 3 for start in (4, 14, 24)):
                frame[32:36, 32:37] = (255, 40, 0)
                frame[50:54, 192:197] = (255, 40, 0)
            tracker.update(frame, vehicles, index / 20)
            self.assertEqual(
                [v["emergency_light_colors"] for v in vehicles],
                [["blue"] if index >= 24 else [], [], []],
            )

    @patch("detect_vehicles.FLASH_MIN_PULSES", 3)
    def test_requires_repeated_red_flashes_on_both_sides_of_the_roof(self):
        tracker = EmergencyLightTracker()
        for index in range(75):
            frame = np.zeros((120, 500, 3), dtype=np.uint8)
            left_flash = any(start <= index < start + 3 for start in (4, 14, 24))
            right_flash = any(start <= index < start + 3 for start in (8, 18, 28))
            vehicles = []
            for slot in range(5):
                left = 20 + slot * 90
                vehicle_class = "bus" if slot == 4 else "car"
                vehicles.append({"box_2d": [left, 38, left + 58, 91], "vehicle_class": vehicle_class})
                row = 75 if slot == 1 else 38
                if left_flash or slot == 2:
                    frame[row:row+4, left+8:left+14] = (120, 85, 220)
                if (right_flash or slot == 2) and slot != 3:
                    frame[row:row+4, left+42:left+48] = (120, 85, 220)

            tracker.update(frame, vehicles, index / 20)
            with self.subTest(frame=index):
                self.assertEqual(
                    [vehicle["emergency_light_colors"] for vehicle in vehicles],
                    [["red"] if 28 <= index <= 44 else [], [], [], [], []],
                )

    def test_red_lights_in_an_overlapping_vehicle_box_are_ignored(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        target = [20, 38, 78, 91]
        other = [20, 13, 78, 43]
        frame[37:41, 28:34] = (120, 85, 220)
        frame[37:41, 62:68] = (120, 85, 220)
        self.assertEqual(red_roof_levels(frame, target, [target]), [135.0, 135.0])
        self.assertEqual(red_roof_levels(frame, target, [target, other]), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
