# WomenGuard AI 🛡️

**An AI-powered women safety monitoring system for detecting SOS signals and possible emergency situations in real time.**

WomenGuard AI combines computer vision, hand gesture recognition and voice recognition to identify potential distress signals, record incident footage and send alerts.

## Features

- **Person Detection & Tracking:** Detects and tracks people using YOLO pose estimation.
- **Gender Classification:** Displays estimated gender classifications.
- **SOS Hand Gesture Detection:** Identifies a predefined SOS hand gesture.
- **Voice SOS Detection:** Recognizes repeated calls for "HELP" using offline speech recognition.
- **Possible Forceful Activity Detection:** Uses movement-based heuristics to flag potentially dangerous interactions.
- **Incident Recording:** Saves video evidence with a pre-event and post-event buffer.
- **Cloud Evidence Storage:** Uploads incident videos to a private Supabase storage bucket.
- **SMS Notifications:** Integrates with Twilio to send emergency notifications.
- **Incident Metadata:** Stores event details and camera location.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Computer Vision | OpenCV, YOLO11 Pose |
| Hand Tracking | MediaPipe Tasks |
| Object Tracking | ByteTrack |
| Voice Recognition | Vosk |
| Dashboard | Streamlit |
| Cloud Storage | Supabase |
| SMS Notifications | Twilio |

## Project Structure

```text
WomenGuard-AI/
│
├── app.py
├── camera.py
├── detector.py
├── gender_detection.py
├── action_detector.py
├── sos_gesture.py
├── hand_person_association.py
├── voice_sos.py
├── incident_manager.py
├── incident_recorder.py
├── notifications.py
├── twilio_sms.py
├── video_upload.py
├── config.py
├── requirements.txt
├── SETUP.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/vinay404found-mark/WomenGuard-Ai.git
cd WomenGuard-Ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure model files

Download and place the required model assets in the expected local paths:

- YOLO pose model: `yolo11n-pose.pt`
- MediaPipe hand landmark model: `models/hand_landmarker.task`
- Vosk English model: `models/vosk-model-small-en-us-0.15/`

Keep downloaded model files outside GitHub.

### 5. Configure credentials

Create `.streamlit/secrets.toml` locally and configure your Twilio and Supabase credentials.

Never upload this file or share API keys publicly.

Use dry-run mode while testing notifications.

### 6. Run the application

```bash
streamlit run app.py
```

## System Workflow

1. Camera captures live video.
2. YOLO detects and tracks people.
3. Hand gesture and voice modules monitor SOS signals.
4. Potential emergency events trigger incident recording.
5. Incident footage and metadata are saved.
6. Video evidence can be uploaded to private Supabase storage.
7. Twilio integration attempts to send an SMS notification.

## Important Limitations

- Person tracking IDs are temporary and do not identify individuals.
- Gender classification is an estimate and should not be treated as verified identity information.
- Forceful activity detection is heuristic-based and may produce false positives.
- Voice recognition may not reliably identify which person called for help.
- SOS and activity detection require real-world testing in different environments.
- SMS delivery depends on provider configuration, account restrictions and network availability.

**WomenGuard AI is an experimental safety-support prototype. It is not a replacement for emergency services or human intervention.**

## Future Improvements

- Improve SOS gesture recognition accuracy.
- Train and evaluate forceful activity detection models.
- Improve person-to-event association.
- Add real-time location integration.
- Improve alert reliability and evidence management.
- Optimize deployment on edge devices such as NVIDIA Jetson Nano.



*Developed as an AI-based women safety monitoring project.*
