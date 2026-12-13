
from ultralytics import YOLO

class PersonDetector:
    def __init__(self):
        self.model = YOLO("yolo11n.pt")

    def detect(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.45,
            verbose=False
        )

        people = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                coords = box.xyxy[0].cpu().numpy().astype(int)
                track_id = box.id

                if track_id is not None:
                    person_id = int(track_id[0].item())
                else:
                    person_id = None

                x1, y1, x2, y2 = coords

                people.append({
                    "id": person_id,
                    "box": (x1, y1, x2, y2)
                })

        return people
