
import cv2
import mediapipe as mp
import os
import time
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class SOSGestureDetector:

    def __init__(self):

        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models",
            "hand_landmarker.task"
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Hand model not found: {model_path}"
            )

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        self.last_timestamp = 0
        self.states = {}
        self.cooldowns = {}

        self.sequence_timeout = 5.0
        self.alert_cooldown = 10.0
        self.margin = 0.20

    def distance(self, a, b):

        return math.hypot(
            a.x - b.x,
            a.y - b.y
        )

    def finger_extended(self, lm, tip, pip):

        wrist = lm[0]

        return (
            self.distance(lm[tip], wrist) >
            self.distance(lm[pip], wrist) * 1.12
        )

    def open_palm(self, lm):

        fingers = [
            self.finger_extended(lm, 8, 6),
            self.finger_extended(lm, 12, 10),
            self.finger_extended(lm, 16, 14),
            self.finger_extended(lm, 20, 18)
        ]

        return all(fingers)

    def thumb_tucked(self, lm):

        palm_width = self.distance(
            lm[5],
            lm[17]
        )

        if palm_width < 0.001:
            return False

        return (
            self.distance(lm[4], lm[9])
            < palm_width * 0.55
        )

    def closed_fingers(self, lm):

        fingers = [
            self.finger_extended(lm, 8, 6),
            self.finger_extended(lm, 12, 10),
            self.finger_extended(lm, 16, 14),
            self.finger_extended(lm, 20, 18)
        ]

        return sum(fingers) <= 1

    def associate_person(self, lm, people, frame_shape):

        h, w = frame_shape[:2]

        points = [
            (int(p.x * w), int(p.y * h))
            for p in lm
        ]

        wrist_x, wrist_y = points[0]

        candidates = []

        for person in people:

            pid = person.get("id")

            if pid is None:
                continue

            x1, y1, x2, y2 = person["box"]

            pad_x = int((x2 - x1) * 0.25)
            pad_y = int((y2 - y1) * 0.25)

            left = max(0, x1 - pad_x)
            top = max(0, y1 - pad_y)
            right = min(w, x2 + pad_x)
            bottom = min(h, y2 + pad_y)

            wrist_inside = (
                left <= wrist_x <= right and
                top <= wrist_y <= bottom
            )

            if not wrist_inside:
                continue

            inside = sum(
                left <= x <= right and
                top <= y <= bottom
                for x, y in points
            )

            ratio = inside / len(points)

            if ratio >= 0.60:
                candidates.append((pid, ratio))

        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        if not candidates:
            return None

        if len(candidates) > 1:

            difference = (
                candidates[0][1] -
                candidates[1][1]
            )

            if difference < self.margin:
                return None

        return candidates[0][0]

    def process(self, frame, people):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            self.last_timestamp + 1,
            time.monotonic_ns() // 1_000_000
        )

        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            image,
            timestamp
        )

        now = time.monotonic()

        events = []

        h, w = frame.shape[:2]

        if not result.hand_landmarks:

            return {
                "frame": frame,
                "events": events
            }

        for index, lm in enumerate(result.hand_landmarks):

            # Associate hand with YOLO person ID.
            pid = self.associate_person(
                lm,
                people,
                frame.shape
            )

            state_key = (
                f"person_{pid}"
                if pid is not None
                else f"unassigned_hand_{index}"
            )

            state = self.states.get(
                state_key,
                {
                    "stage": 0,
                    "start": now
                }
            )

            stage = state["stage"]

            is_open = self.open_palm(lm)
            is_tucked = self.thumb_tucked(lm)
            is_closed = self.closed_fingers(lm)

            # Sequence timeout.
            if now - state["start"] > self.sequence_timeout:

                stage = 0
                state["start"] = now

            # STAGE 0: Open palm.
            if stage == 0:

                if is_open:

                    stage = 1
                    state["start"] = now

            # STAGE 1: Thumb tucked into palm.
            elif stage == 1:

                if is_tucked and not is_open:

                    stage = 2

                elif not is_open and not is_tucked:

                    stage = 0

            # STAGE 2: Fingers close over thumb.
            elif stage == 2:

                if is_closed and is_tucked:

                    last = self.cooldowns.get(
                        state_key,
                        0
                    )

                    if now - last >= self.alert_cooldown:

                        events.append({
                            "type": "SOS",
                            "person_id": pid,
                            "hand": index,
                            "message": "SOS gesture sequence detected",
                            "association": (
                                "matched"
                                if pid is not None
                                else "unassigned"
                            )
                        })

                        self.cooldowns[state_key] = now

                    stage = 0
                    state["start"] = now

                elif is_open:

                    stage = 1
                    state["start"] = now

                elif not is_tucked:

                    stage = 0

            state["stage"] = stage
            self.states[state_key] = state

            # Draw landmarks.
            for p in lm:

                cv2.circle(
                    frame,
                    (int(p.x * w), int(p.y * h)),
                    3,
                    (0, 255, 0),
                    -1
                )

            label = (
                f"P{pid} SOS Stage {stage}"
                if pid is not None
                else f"Unassigned Hand Stage {stage}"
            )

            cv2.putText(
                frame,
                label,
                (20, 35 + index * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        # Display SOS event.
        if events:

            cv2.putText(
                frame,
                "SOS DETECTED!",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

        return {
            "frame": frame,
            "events": events
        }

    def close(self):

        self.detector.close()
