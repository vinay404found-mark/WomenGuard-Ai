import cv2
import json
import time
import threading
from pathlib import Path
from collections import deque
from datetime import datetime


class IncidentRecorder:
    """Keeps a rolling camera buffer and saves a clip around each incident."""

    def __init__(
        self,
        output_folder="evidence",
        camera_location="Block A - Ground Floor",
        pre_seconds=6,
        post_seconds=10,
        output_fps=15,
        on_recording_complete=None,
    ):
        self.base_dir = Path(__file__).resolve().parent
        self.output_dir = self.base_dir / output_folder
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.camera_location = camera_location
        self.pre_seconds = float(pre_seconds)
        self.post_seconds = float(post_seconds)
        self.output_fps = float(output_fps)
        self.on_recording_complete = on_recording_complete

        self.frame_buffer = deque()
        self.writer = None
        self.current_video_path = None
        self.current_metadata_path = None
        self.current_incidents = []
        self.recording_until = 0.0
        self.frame_size = None
        self.lock = threading.Lock()

    def add_frame(self, frame):
        if frame is None:
            return

        now = time.monotonic()
        clean_frame = frame.copy()

        with self.lock:
            self.frame_buffer.append((now, clean_frame))
            cutoff = now - self.pre_seconds
            while self.frame_buffer and self.frame_buffer[0][0] < cutoff:
                self.frame_buffer.popleft()

            if self.writer is not None:
                if clean_frame.shape[1::-1] == self.frame_size:
                    self.writer.write(clean_frame)
                if now >= self.recording_until:
                    self._finish_recording()

    def trigger(self, event_type, details=None):
        incident = {
            "event_type": str(event_type),
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "camera_location": self.camera_location,
            "details": details or {},
        }

        with self.lock:
            if self.writer is not None:
                self.current_incidents.append(incident)
                self.recording_until = max(
                    self.recording_until,
                    time.monotonic() + self.post_seconds,
                )
                print(f"Additional incident added to clip: {event_type}", flush=True)
                return

            if not self.frame_buffer:
                print("Recorder: no buffered frames yet; incident was not recorded.", flush=True)
                return

            first_frame = self.frame_buffer[-1][1]
            height, width = first_frame.shape[:2]
            self.frame_size = (width, height)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.current_video_path = self.output_dir / f"incident_{stamp}.mp4"
            self.current_metadata_path = self.output_dir / f"incident_{stamp}.json"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.current_video_path), fourcc, self.output_fps, self.frame_size
            )

            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                print("Recorder ERROR: could not create MP4 video.", flush=True)
                return

            for _, buffered_frame in self.frame_buffer:
                if buffered_frame.shape[1::-1] == self.frame_size:
                    self.writer.write(buffered_frame)

            self.current_incidents = [incident]
            self.recording_until = time.monotonic() + self.post_seconds
            print(f"INCIDENT RECORDING STARTED: {self.current_video_path}", flush=True)

    def _finish_recording(self):
        if self.writer is None:
            return

        video_path = self.current_video_path
        metadata_path = self.current_metadata_path
        incidents = list(self.current_incidents)

        self.writer.release()
        self.writer = None

        metadata = {
            "camera_location": self.camera_location,
            "video_file": video_path.name,
            "incidents": incidents,
            "recording_completed": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

        saved_ok = False
        try:
            with metadata_path.open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, ensure_ascii=False)
            saved_ok = video_path.is_file() and video_path.stat().st_size > 0
            if saved_ok:
                print(f"INCIDENT VIDEO SAVED: {video_path}", flush=True)
                print(f"INCIDENT METADATA SAVED: {metadata_path}", flush=True)
            else:
                print("RECORDER ERROR: video file is missing or empty; no alert queued.", flush=True)
        except Exception as error:
            print(f"METADATA SAVE ERROR: {error}", flush=True)

        # Callback must only enqueue work; never perform network requests here.
        if saved_ok and self.on_recording_complete:
            try:
                self.on_recording_complete(str(video_path), metadata)
            except Exception as error:
                print(f"NOTIFICATION QUEUE ERROR: {error}", flush=True)

        self.current_video_path = None
        self.current_metadata_path = None
        self.current_incidents = []
        self.recording_until = 0.0
        self.frame_size = None

    def close(self):
        with self.lock:
            if self.writer is not None:
                self._finish_recording()
        print("Incident recorder stopped.", flush=True)
