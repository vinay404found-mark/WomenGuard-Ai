
import cv2
import torch
from PIL import Image
from transformers import pipeline


class GenderDetector:

    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1

        print("Loading pretrained gender classification model...")

        self.model = pipeline(
            "image-classification",
            model="NTQAI/pedestrian_gender_recognition",
            device=device
        )

        self.cache = {}

        print("Gender model loaded successfully!")

    def predict(self, frame, box, person_id):

        if person_id is None:
            return "Unknown", 0.0

        # Reuse previous prediction for this tracking ID
        if person_id in self.cache:
            return self.cache[person_id]

        x1, y1, x2, y2 = box

        h, w = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0 or crop.shape[0] < 80 or crop.shape[1] < 30:
            return "Unknown", 0.0

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        try:
            result = self.model(image)[0]

            raw_label = result["label"]
            confidence = float(result["score"])

            label = raw_label.lower()

            if "female" in label or "woman" in label:
                prediction = "Female"
            elif "male" in label or "man" in label:
                prediction = "Male"
            else:
                prediction = "Unknown"

            # Avoid displaying uncertain predictions
            if confidence < 0.65:
                prediction = "Uncertain"

            self.cache[person_id] = (prediction, confidence)

            return prediction, confidence

        except Exception as error:
            print("Gender prediction error:", error)
            return "Unknown", 0.0
