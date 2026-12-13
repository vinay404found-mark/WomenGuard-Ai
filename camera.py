
import cv2

class Camera:
    def __init__(self, camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)

    def read(self):
        if not self.cap.isOpened():
            return None

        success, frame = self.cap.read()

        if success:
            return frame

        return None

    def release(self):
        self.cap.release()
