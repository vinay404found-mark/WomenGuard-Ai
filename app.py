import streamlit as st
import cv2
import time
import threading
import queue
from datetime import datetime

from incident_recorder import IncidentRecorder
from gender_detection import GenderDetector
from camera import Camera
from detector import PersonDetector
from sos_gesture import SOSGestureDetector
from action_detector import ForcefulActionDetector
from voice_sos import VoiceSOSDetector


st.set_page_config(
    page_title="WomenGuard AI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ WomenGuard AI")
st.caption("AI-powered women's safety monitoring system")


# SESSION STATE
DEFAULTS = {
    "running": False,
    "detector": None,
    "gender_model": None,
    "sos_model": None,
    "action_model": None,
    "incident_log": [],
    "active_sos_ids": set(),
    "hand_sos_count": 0,
    "voice_sos_count": 0,
    "action_event_count": 0,
    "voice_error": None,
    "voice_active": False,
    "camera_active": False,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def add_incident(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.incident_log.append(f"[{timestamp}] {message}")
    st.session_state.incident_log = st.session_state.incident_log[-200:]
    print(message, flush=True)


def voice_worker(detector, stop_event, event_queue, error_queue):
    """Background worker: it must not read or modify Streamlit session state."""
    print("VOICE WORKER STARTED", flush=True)
    try:
        while not stop_event.is_set():
            for event in detector.check_voice():
                event_queue.put(event)
                print("VOICE EVENT ADDED TO QUEUE:", event, flush=True)
            time.sleep(0.05)
    except Exception as error:
        error_queue.put(str(error))
        print("VOICE WORKER ERROR:", error, flush=True)


# LOAD MODELS
if st.session_state.detector is None:
    with st.spinner("Loading YOLO pose model..."):
        st.session_state.detector = PersonDetector()

if st.session_state.gender_model is None:
    with st.spinner("Loading gender model..."):
        st.session_state.gender_model = GenderDetector()

if st.session_state.sos_model is None:
    with st.spinner("Loading hand SOS model..."):
        st.session_state.sos_model = SOSGestureDetector()

if st.session_state.action_model is None:
    st.session_state.action_model = ForcefulActionDetector()


# DASHBOARD CONTROLS
st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    start = st.button(
        "▶ Start Monitoring",
        width="stretch",
        disabled=st.session_state.running,
    )

with col2:
    stop = st.button(
        "⏹ Stop Monitoring",
        width="stretch",
        disabled=not st.session_state.running,
    )

with col3:
    st.metric("System", "WomenGuard AI")

if start:
    st.session_state.running = True
    st.session_state.voice_error = None

if stop:
    st.session_state.running = False


# DASHBOARD DISPLAY AREAS
left, right = st.columns([3, 1])

with left:
    st.subheader("📹 Live Camera")
    display = st.empty()

with right:
    st.subheader("📊 Monitoring")
    count_display = st.empty()
    status_display = st.empty()
    voice_status_display = st.empty()
    hand_sos_display = st.empty()
    voice_sos_display = st.empty()
    action_display = st.empty()
    st.subheader("🚨 Incident Log")
    log_display = st.empty()


# MONITORING
if st.session_state.running:
    camera = Camera(0)
    recorder = IncidentRecorder(
        output_folder="evidence",
        camera_location="Block A - Ground Floor",  # CHANGE THIS TO YOUR CAMERA'S LOCATION
        pre_seconds=6,
        post_seconds=10,
        output_fps=15,
    )

    voice_detector = None
    voice_thread = None
    voice_stop = threading.Event()
    voice_event_queue = queue.Queue()
    voice_error_queue = queue.Queue()

    try:
        if not camera.cap.isOpened():
            st.error("Camera not available.")
            st.session_state.running = False
        else:
            print("Initializing voice detector...", flush=True)
            voice_detector = VoiceSOSDetector()
            voice_detector.start()

            voice_thread = threading.Thread(
                target=voice_worker,
                args=(voice_detector, voice_stop, voice_event_queue, voice_error_queue),
                daemon=True,
            )
            voice_thread.start()

            st.session_state.voice_active = True
            st.session_state.camera_active = True
            status_display.success("Camera Active")
            voice_status_display.success("Microphone Listening")
            print("CAMERA AND VOICE MONITORING STARTED", flush=True)

            while st.session_state.running:
                # 1. Process queued voice SOS events on the Streamlit thread.
                while True:
                    try:
                        event = voice_event_queue.get_nowait()
                    except queue.Empty:
                        break

                    st.session_state.voice_sos_count += 1
                    add_incident(
                        f"🚨 VOICE SOS | {event.get('message', 'Voice SOS detected')} | "
                        f"Recognized: {event.get('recognized_text', '')}"
                    )
                    recorder.trigger(
                        "VOICE_SOS",
                        {
                            "message": event.get("message", "Voice SOS detected"),
                            "recognized_text": event.get("recognized_text", ""),
                        },
                    )

                # 2. Receive background voice errors.
                while True:
                    try:
                        error = voice_error_queue.get_nowait()
                    except queue.Empty:
                        break
                    st.session_state.voice_error = error

                # 3. Read camera frame.
                frame = camera.read()
                if frame is None:
                    st.error("Unable to read camera frame.")
                    break

                # 4. Person detection.
                people = st.session_state.detector.detect(frame)

                # 5. Hand SOS detection.
                sos_result = st.session_state.sos_model.process(frame, people)
                frame = sos_result["frame"]

                for event in sos_result["events"]:
                    pid = event.get("person_id")
                    st.session_state.hand_sos_count += 1

                    add_incident(
                        f"🚨 HAND SOS | Person ID: {pid} | "
                        f"Association: {event.get('association', 'unknown')} | "
                        f"{event.get('message', 'Hand SOS detected')}"
                    )

                    recorder.trigger(
                        "HAND_SOS",
                        {
                            "person_id": pid,
                            "association": event.get("association"),
                            "message": event.get("message"),
                        },
                    )

                    if pid is not None:
                        st.session_state.active_sos_ids.add(pid)
                        st.session_state.action_model.activate(pid)

                # 6. Possible forceful-action heuristics.
                action_events = st.session_state.action_model.analyze(
                    people,
                    frame.shape,
                )

                for event in action_events:
                    st.session_state.action_event_count += 1
                    add_incident(
                        f"{event.get('type', 'ACTION_EVENT')} | "
                        f"Person ID: {event.get('person_id')} | "
                        f"{event.get('message', '')}"
                    )
                    recorder.trigger(
                        "POSSIBLE_FORCEFUL_ACTIVITY",
                        {
                            "person_id": event.get("person_id"),
                            "event_type": event.get("type"),
                            "message": event.get("message"),
                        },
                    )

                # 7. Person labels and boxes.
                for person in people:
                    x1, y1, x2, y2 = person["box"]
                    pid = person.get("id")

                    gender, confidence = st.session_state.gender_model.predict(
                        frame,
                        person["box"],
                        pid,
                    )

                    label = f"P{pid} | {gender}" if pid is not None else f"Person | {gender}"
                    is_sos = pid is not None and pid in st.session_state.active_sos_ids
                    color = (0, 0, 255) if is_sos else (0, 255, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                    )

                # 8. Feed every processed frame to the rolling evidence buffer.
                recorder.add_frame(frame)

                # 9. Display camera and dashboard metrics.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                display.image(rgb_frame, channels="RGB", width="stretch")

                count_display.metric("Tracked People", len(people))
                hand_sos_display.metric("Hand SOS Events", st.session_state.hand_sos_count)
                voice_sos_display.metric("Voice SOS Events", st.session_state.voice_sos_count)
                action_display.metric("Action Events", st.session_state.action_event_count)
                log_display.write(st.session_state.incident_log[-10:])

                if st.session_state.voice_error:
                    voice_status_display.error(st.session_state.voice_error)
                else:
                    voice_status_display.success("Microphone Listening")

                time.sleep(0.03)

    except Exception as error:
        st.error(f"Monitoring error: {error}")
        print("MONITORING ERROR:", error, flush=True)

    finally:
        # Stop worker before closing microphone.
        voice_stop.set()
        if voice_thread is not None:
            voice_thread.join(timeout=3)

        if voice_detector is not None:
            voice_detector.stop()

        # Finish any active evidence clip and release camera.
        recorder.close()
        camera.release()

        st.session_state.voice_active = False
        st.session_state.camera_active = False
        st.session_state.running = False

        status_display.warning("Monitoring stopped")
        voice_status_display.warning("Microphone stopped")

else:
    display.info("Press Start Monitoring to begin.")
    count_display.metric("Tracked People", 0)
    status_display.warning("Camera Offline")
    voice_status_display.warning("Microphone Offline")
    hand_sos_display.metric("Hand SOS Events", st.session_state.hand_sos_count)
    voice_sos_display.metric("Voice SOS Events", st.session_state.voice_sos_count)
    action_display.metric("Action Events", st.session_state.action_event_count)
    log_display.write(st.session_state.incident_log[-10:])
