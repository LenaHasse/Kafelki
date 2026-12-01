import io
import json
import unittest
from threading import Event
from unittest.mock import patch

import numpy as np

from beacon_detector import BeaconDetection
from detect_vehicles import BeaconSupport, EmergencyLightTracker, annotate, process_live, red_roof_levels
from vehicle_reid import VehicleReID


class EmergencyLightTrackerTest(unittest.TestCase):
    def test_reid_recovers_identity_after_a_cut_but_resets_flashes(self):
        class Appearance:
            def encode(self, frame, box):
                return np.array([1.0, 0.0])

        tracker = EmergencyLightTracker(reid=VehicleReID(Appearance()))
        dark = np.zeros((120, 200, 3), dtype=np.uint8)
        light = np.full_like(dark, 200)
        first = {"box_2d": [20, 38, 78, 91], "vehicle_class": "car"}
        tracker.update(dark, [first], 0.0)
        tracker.tracks[first["local_track_id"]].signals[0].active_until = 5.0
        tracker.update(dark, [first], 0.1)
        self.assertTrue(first["emergency_lights_active"])

        second = {"box_2d": [23, 38, 81, 91], "vehicle_class": "emergency vehicle"}
        tracker.update(light, [second], 0.2)
        self.assertEqual(second["track_id"], first["track_id"])
        self.assertNotEqual(second["local_track_id"], first["local_track_id"])
        self.assertTrue(second["reidentified"])
        self.assertFalse(second["emergency_lights_active"])

    def test_reid_gives_a_new_id_for_an_ambiguous_match_in_a_new_source(self):
        class Appearance:
            def encode(self, frame, box):
                return np.array([1.0, 0.0])

        reid = VehicleReID(Appearance())
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        tracker = EmergencyLightTracker(reid=reid)
        vehicles = [{"box_2d": [x, 38, x + 58, 91], "vehicle_class": "car"} for x in (20, 100)]
        tracker.update(frame, vehicles, 0.0)
        tracker.update(frame, vehicles, 0.1)
        previous_ids = {v["track_id"] for v in vehicles}

        other_camera = EmergencyLightTracker(reid=reid)
        new = {"box_2d": [60, 38, 118, 91], "vehicle_class": "car"}
        other_camera.update(frame, [new], 0.0)
        self.assertNotIn(new["track_id"], previous_ids)
        self.assertFalse(new["reidentified"])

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

    def test_emergency_only_annotations_show_confidence_for_active_vehicle(self):
        frame = np.zeros((90, 300, 3), dtype=np.uint8)
        vehicles = [
            {"box_2d": [10, 30, 70, 80], "confidence": 0.9, "track_id": 1,
             "beacon": {"box_2d": [26, 22, 47, 28]}},
            {"box_2d": [230, 30, 290, 80], "confidence": 0.87, "track_id": 2,
             "emergency_lights_active": True},
        ]
        with patch("detect_vehicles.cv2.putText") as put_text:
            annotate(frame, vehicles, emergency_only=True)

        self.assertFalse(frame[:, :70].any())
        self.assertEqual(frame[30, 230].tolist(), [255, 130, 0])
        put_text.assert_called_once()
        self.assertEqual(put_text.call_args.args[1], "87% AKTYWNE KOGUTY ID 2")
        self.assertLess(put_text.call_args.args[2][0], 230)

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

    def test_blue_contrast_finds_a_light_bar_inside_the_vehicle_box(self):
        tracker = EmergencyLightTracker(blue_contrast=True)
        # The box touches the top edge of the frame, so there is nothing above it.
        vehicle = {"box_2d": [20, 0, 78, 53], "vehicle_class": "car"}
        for index in range(28):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            if any(start <= index < start + 3 for start in (4, 14, 24)):
                frame[2:6, 32:37] = (255, 40, 0)
            tracker.update(frame, [vehicle], index / 20)
        self.assertEqual(vehicle["emergency_light_colors"], ["blue"])

    def test_red_already_lit_in_the_first_frame_is_not_a_flash(self):
        tracker = EmergencyLightTracker()
        vehicle = {"box_2d": [20, 38, 78, 91], "vehicle_class": "car"}
        for index in range(20):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            # Steady red on both sides, with one dip and one return.
            if not 5 <= index < 8:
                frame[38:42, 28:34] = (120, 85, 220)
                frame[38:42, 62:68] = (120, 85, 220)
            tracker.update(frame, [vehicle], index / 20)
            self.assertEqual(vehicle["emergency_light_colors"], [])

    @patch("detect_vehicles.FLASH_MIN_PULSES", 2)
    def test_red_flicker_on_a_small_red_car_is_not_a_flash(self):
        tracker = EmergencyLightTracker()
        vehicle = {"box_2d": [20, 38, 42, 60], "vehicle_class": "car"}
        for index in range(30):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            # Compression makes the whole red body pulse on both sides of the roof.
            frame[30:60, 20:42] = (120, 85, 220) if index % 6 < 3 else (60, 40, 110)
            tracker.update(frame, [vehicle], index / 20)
            self.assertEqual(vehicle["emergency_light_colors"], [])

    def test_one_red_patch_in_the_middle_of_the_roof_is_not_two_lamps(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        box = [20, 38, 80, 91]
        frame[38:42, 49:51] = (120, 85, 220)
        self.assertEqual(red_roof_levels(frame, box, [box]), [0.0, 0.0])

    def test_emergency_vehicle_without_lights_is_not_marked(self):
        tracker = EmergencyLightTracker(blue_contrast=True)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        frame_out = frame.copy()
        for index in range(10):
            ambulance = {"box_2d": [20, 38, 78, 91], "vehicle_class": "emergency vehicle", "confidence": 0.9}
            tracker.update(frame, [ambulance], index / 20)
        self.assertTrue(tracker.tracks[ambulance["track_id"]].emergency)
        self.assertFalse(ambulance["emergency_lights_active"])
        self.assertNotIn("emergency_vehicle", ambulance)
        annotate(frame_out, [ambulance])
        self.assertTrue(np.all(frame_out[38, 20:78] == (0, 220, 100)))

    def test_emergency_label_on_a_duplicate_box_counts_for_the_kept_vehicle(self):
        tracker = EmergencyLightTracker()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        for index in range(3):
            truck = {"box_2d": [20, 38, 78, 91], "vehicle_class": "truck", "confidence": 0.8}
            label = {"box_2d": [21, 39, 78, 91], "vehicle_class": "emergency vehicle", "confidence": 0.65}
            vehicles = [truck, label]
            tracker.update(frame, vehicles, index / 20)
            self.assertEqual(vehicles, [truck])
        self.assertTrue(tracker.tracks[truck["track_id"]].emergency)

    def test_emergency_labels_add_up_on_a_track(self):
        tracker = EmergencyLightTracker()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        labels = ["emergency vehicle", "truck", "emergency vehicle", "truck", "emergency vehicle", "truck", "car"]
        recognised = []
        for index, vehicle_class in enumerate(labels):
            vehicle = {"box_2d": [20, 38, 78, 91], "vehicle_class": vehicle_class, "confidence": 0.45}
            tracker.update(frame, [vehicle], index / 20)
            recognised.append(tracker.tracks[vehicle["track_id"]].emergency)
        self.assertEqual(recognised, [False, False, False, False, True, True, True])

    def test_one_emergency_label_does_not_lower_the_flash_threshold(self):
        tracker = EmergencyLightTracker(blue_contrast=True)
        for index in range(28):
            frame = np.zeros((120, 120, 3), dtype=np.uint8)
            if any(start <= index < start + 3 for start in (4, 14, 24)):
                frame[32:36, 32:37] = (220, 40, 180)
            vehicle_class = "emergency vehicle" if index == 0 else "car"
            vehicle = {"box_2d": [20, 38, 78, 91], "vehicle_class": vehicle_class, "confidence": 0.9}
            tracker.update(frame, [vehicle], index / 20)
        self.assertEqual(vehicle["emergency_light_colors"], [])

    def test_faint_blue_flashes_count_only_on_an_emergency_vehicle(self):
        tracker = EmergencyLightTracker(blue_contrast=True)
        ambulance = {"box_2d": [20, 38, 78, 91], "vehicle_class": "emergency vehicle", "confidence": 0.9}
        car = {"box_2d": [110, 38, 168, 91], "vehicle_class": "car", "confidence": 0.9}
        for index in range(28):
            frame = np.zeros((120, 200, 3), dtype=np.uint8)
            if any(start <= index < start + 3 for start in (4, 14, 24)):
                # Faint daylight flash: strength about 40, below the normal contrast of 65.
                frame[32:36, 32:37] = (220, 40, 180)
                frame[32:36, 122:127] = (220, 40, 180)
            vehicles = [dict(ambulance), dict(car)]
            tracker.update(frame, vehicles, index / 20)
        self.assertEqual([v["emergency_light_colors"] for v in vehicles], [["blue"], []])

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
