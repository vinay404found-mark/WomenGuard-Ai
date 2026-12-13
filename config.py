
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = BASE_DIR / "evidence"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"

for folder in (EVIDENCE_DIR, DATABASE_DIR, MODELS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# YOLO model
YOLO_MODEL = "yolo11n.pt"
CONFIDENCE = 0.45

# Camera
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Camera/site information: replace with your actual CCTV block details
CAMERA_NAME = "Camera 01"
BLOCK_NAME = "Main Block"
SITE_LOCATION = "CVR College of Engineering, Hyderabad, Telangana, India"

# Voice SOS
VOICE_KEYWORD = "help"
VOICE_REPEAT_COUNT = 3
VOICE_WINDOW_SECONDS = 10

# Incident settings
VIDEO_BEFORE_SECONDS = 5
VIDEO_AFTER_SECONDS = 10
ALERT_COOLDOWN_SECONDS = 30

# Notifications disabled until credentials and recipients are configured
ENABLE_EMAIL = False
ENABLE_SMS = False
