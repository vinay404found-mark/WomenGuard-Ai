
import os
import re
import json
import time
import queue

import sounddevice as sd
from vosk import Model, KaldiRecognizer


class VoiceSOSDetector:

    def __init__(self):

        self.model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models",
            "vosk-model-small-en-us-0.15"
        )

        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(
                f"Vosk model not found: {self.model_path}"
            )

        print("Loading offline voice model...")

        self.model = Model(self.model_path)
        self.recognizer = KaldiRecognizer(
            self.model,
            16000
        )

        self.audio_queue = queue.Queue()
        self.help_times = []

        self.running = False
        self.stream = None

        self.window_seconds = 10
        self.alert_cooldown = 15
        self.last_alert = 0

        self.audio_chunks = 0

        print("Vosk model loaded successfully!")

    def audio_callback(self, indata, frames, callback_time, status):

        if status:
            print("Microphone status:", status)

        self.audio_queue.put(bytes(indata))

        self.audio_chunks += 1

        if self.audio_chunks % 50 == 0:
            print(
                "🎤 MIC AUDIO RECEIVED:",
                self.audio_chunks
            )

    def start(self):

        if self.running:
            return

        try:
            self.running = True

            self.stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=8000,
                dtype="int16",
                channels=1,
                callback=self.audio_callback
            )

            self.stream.start()

            print("🎤 Voice SOS listening started.")

        except Exception as error:
            self.running = False
            print("MICROPHONE ERROR:", error)
            raise

    def check_voice(self):

        alerts = []

        while True:

            try:
                audio_data = self.audio_queue.get_nowait()
            except queue.Empty:
                break

            try:

                if self.recognizer.AcceptWaveform(audio_data):

                    result = json.loads(
                        self.recognizer.Result()
                    )

                    text = result.get("text", "").lower()

                    print(
                        "🗣️ VOSK RECOGNIZED:",
                        repr(text)
                    )

                    if not text:
                        continue

                    words = re.findall(
                        r"\bhelp\b",
                        text
                    )

                    for _ in words:

                        now = time.monotonic()

                        self.help_times = [
                            t for t in self.help_times
                            if now - t <= self.window_seconds
                        ]

                        self.help_times.append(now)

                        print(
                            "HELP COUNT:",
                            len(self.help_times)
                        )

                        if len(self.help_times) >= 3:

                            if (
                                now - self.last_alert
                                >= self.alert_cooldown
                            ):

                                alert = {
                                    "type": "VOICE_SOS",
                                    "message": (
                                        "Voice SOS: Help detected "
                                        "3 times within 10 seconds"
                                    ),
                                    "recognized_text": text,
                                    "timestamp": time.strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    )
                                }

                                alerts.append(alert)

                                print(
                                    "🚨 VOICE SOS ALERT TRIGGERED!"
                                )

                                self.last_alert = now

                            self.help_times.clear()

            except Exception as error:
                print("VOICE PROCESSING ERROR:", error)

        return alerts

    def stop(self):

        self.running = False

        if self.stream is not None:

            try:
                self.stream.stop()
                self.stream.close()

            except Exception as error:
                print("MICROPHONE STOP ERROR:", error)

            self.stream = None

        print("Voice SOS listening stopped.")
