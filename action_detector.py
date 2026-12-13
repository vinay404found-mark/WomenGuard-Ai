
import time
import math
from collections import defaultdict, deque


class ForcefulActionDetector:

    def __init__(self):

        self.active_ids = set()
        self.history = defaultdict(
            lambda: deque(maxlen=15)
        )
        self.last_event = {}

        self.cooldown = 5.0

    def activate(self, person_id):

        if person_id is not None:
            self.active_ids.add(person_id)

    def deactivate(self, person_id=None):

        if person_id is None:
            self.active_ids.clear()
        else:
            self.active_ids.discard(person_id)

    def distance(self, a, b):

        return math.hypot(
            a[0] - b[0],
            a[1] - b[1]
        )

    def emit(self, event_type, person_id, message, now):

        key = (event_type, person_id)

        if now - self.last_event.get(key, 0) < self.cooldown:
            return None

        self.last_event[key] = now

        return {
            "type": event_type,
            "person_id": person_id,
            "message": message,
            "review_required": True
        }

    def analyze(self, people, frame_shape):

        now = time.monotonic()
        events = []

        for target_id in list(self.active_ids):

            target = next(
                (
                    p for p in people
                    if p.get("id") == target_id
                ),
                None
            )

            if target is None:
                continue

            x1, y1, x2, y2 = target["box"]

            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)

            center = (
                (x1 + x2) / 2,
                (y1 + y2) / 2
            )

            history = self.history[target_id]

            previous_center = (
                history[-1][0] if history else None
            )

            movement = 0.0

            if previous_center is not None:

                movement = (
                    self.distance(center, previous_center)
                    / max(bw, bh)
                )

            history.append((center, now))

            # Indicator 1: unusual sudden movement.
            if movement > 0.18:

                event = self.emit(
                    "SUDDEN_MOVEMENT",
                    target_id,
                    "Unusual sudden body movement",
                    now
                )

                if event:
                    events.append(event)

            # Indicator 2: possible horizontal posture.
            kp = target.get("keypoints", [])

            if len(kp) >= 17:

                def get_point(i):

                    px, py, confidence = kp[i]

                    if confidence < 0.35:
                        return None

                    return (px, py)

                shoulders = [
                    get_point(5),
                    get_point(6)
                ]

                hips = [
                    get_point(11),
                    get_point(12)
                ]

                shoulders = [p for p in shoulders if p]
                hips = [p for p in hips if p]

                if shoulders and hips:

                    sx = sum(p[0] for p in shoulders) / len(shoulders)
                    sy = sum(p[1] for p in shoulders) / len(shoulders)

                    hx = sum(p[0] for p in hips) / len(hips)
                    hy = sum(p[1] for p in hips) / len(hips)

                    horizontal = (
                        abs(sx - hx) > abs(sy - hy) * 1.4
                        and bw > bh * 0.85
                    )

                    if horizontal:

                        event = self.emit(
                            "POSSIBLE_FALL",
                            target_id,
                            "Possible fallen or horizontal posture",
                            now
                        )

                        if event:
                            events.append(event)

            # Indicator 3: nearby person.
            for other in people:

                other_id = other.get("id")

                if other_id is None or other_id == target_id:
                    continue

                ox1, oy1, ox2, oy2 = other["box"]

                other_center = (
                    (ox1 + ox2) / 2,
                    (oy1 + oy2) / 2
                )

                separation = (
                    self.distance(center, other_center)
                    / max(bw, bh)
                )

                if separation < 1.0:

                    event = self.emit(
                        "CLOSE_INTERACTION",
                        target_id,
                        f"Person {other_id} is very close",
                        now
                    )

                    if event:
                        event["nearby_person_id"] = other_id
                        events.append(event)

        return events
