
class HandPersonAssociation:

    def __init__(self):
        self.margin = 0.15

    def associate(self, hand_landmarks, people, frame_shape):

        h, w = frame_shape[:2]

        if not hand_landmarks or not people:
            return None

        # Convert hand landmarks to pixel coordinates.
        points = [
            (int(p.x * w), int(p.y * h))
            for p in hand_landmarks
        ]

        wrist_x, wrist_y = points[0]

        candidates = []

        for person in people:

            person_id = person.get("id")

            if person_id is None:
                continue

            x1, y1, x2, y2 = person["box"]

            # Expand the person's box slightly.
            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.15)

            left = max(0, x1 - pad_x)
            top = max(0, y1 - pad_y)
            right = min(w, x2 + pad_x)
            bottom = min(h, y2 + pad_y)

            inside = sum(
                left <= x <= right and
                top <= y <= bottom
                for x, y in points
            )

            ratio = inside / len(points)

            wrist_inside = (
                left <= wrist_x <= right and
                top <= wrist_y <= bottom
            )

            # Reject weak matches.
            if not wrist_inside or ratio < 0.60:
                continue

            score = ratio + 0.5

            candidates.append({
                "person_id": person_id,
                "score": score
            })

        if not candidates:
            return None

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # Reject ambiguous associations.
        if len(candidates) > 1:

            difference = (
                candidates[0]["score"] -
                candidates[1]["score"]
            )

            if difference < self.margin:
                return None

        return candidates[0]["person_id"]
