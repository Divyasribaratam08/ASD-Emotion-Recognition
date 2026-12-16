
import cv2
import json
import time
import numpy as np
import sounddevice as sd
import torch

from pathlib import Path
from datetime import datetime
from fer.fer import FER
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification
)

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

OUTPUT_FILE = ROOT / "face_speech_fusion.json"

MODEL_NAME = "Dpngtm/wav2vec2-emotion-recognition"

SAMPLE_RATE = 16000
CHUNK_DURATION = 3

EMOTION_ORDER = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

EMOTION_MAPPING = {
    "angry": "angry",
    "calm": "neutral",
    "disgust": "disgust",
    "fearful": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprised": "surprise"
}


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

print("Loading facial emotion model...")
face_detector = FER()

print("Loading speech emotion model...")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_NAME
)

speech_model = AutoModelForAudioClassification.from_pretrained(
    MODEL_NAME
)

speech_model.eval()

print("Both models loaded successfully!")


# --------------------------------------------------
# SPEECH EMOTION PREDICTION
# --------------------------------------------------

def predict_speech_emotion(audio):

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = speech_model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    result = {
        emotion: 0.0
        for emotion in EMOTION_ORDER
    }

    for index, probability in enumerate(probabilities):

        model_label = (
            speech_model.config.id2label[index].lower()
        )

        emotion = EMOTION_MAPPING.get(model_label)

        if emotion:
            result[emotion] = float(probability.item())

    return result


# --------------------------------------------------
# FACIAL EMOTION PREDICTION
# --------------------------------------------------

def predict_face_emotion(frame):

    detections = face_detector.detect_emotions(frame)

    if not detections:
        return None

    # Use the largest detected face
    detection = max(
        detections,
        key=lambda item: item["box"][2] * item["box"][3]
    )

    emotions = detection["emotions"]

    return {
        emotion: float(emotions.get(emotion, 0.0))
        for emotion in EMOTION_ORDER
    }


# --------------------------------------------------
# FUSION
# --------------------------------------------------

def fuse_emotions(face_emotions, speech_emotions):

    fused = {}

    for emotion in EMOTION_ORDER:

        fused[emotion] = (
            face_emotions[emotion] +
            speech_emotions[emotion]
        ) / 2.0

    predicted_emotion = max(
        fused,
        key=fused.get
    )

    return fused, predicted_emotion


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam.")

    print("\nFACE + SPEECH EMOTION FUSION STARTED")
    print("Speak naturally in front of the camera.")
    print("Press Q to stop.\n")

    records = []

    latest_face_emotions = None

    try:

        while True:

            # Record one audio chunk
            print("Recording audio for 3 seconds...")

            audio_start = time.time()

            recording = sd.rec(
                int(CHUNK_DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32"
            )

            # Capture webcam frames during recording
            face_observations = []

            while True:

                ret, frame = camera.read()

                if not ret:
                    break

                frame_time = time.time()

                face_emotions = predict_face_emotion(frame)

                if face_emotions is not None:

                    latest_face_emotions = face_emotions

                    face_observations.append(
                        face_emotions
                    )

                    x = max(0, 10)
                    y = 35

                    label = max(
                        face_emotions,
                        key=face_emotions.get
                    )

                    cv2.putText(
                        frame,
                        "Face: " + label,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "No face detected",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow(
                    "Face + Speech Emotion Fusion",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

                if time.time() - audio_start >= CHUNK_DURATION:
                    break

            sd.wait()

            audio_end = time.time()

            audio = recording.flatten()

            if not np.isfinite(audio).all():
                print("Invalid audio. Skipping chunk.")
                continue

            if np.max(np.abs(audio)) < 0.001:
                print("No audible input. Skipping chunk.")
                continue

            if not face_observations:
                print("No face detected during this chunk.")
                continue

            # Average facial predictions across this audio window
            face_emotions = {
                emotion: float(
                    np.mean([
                        observation[emotion]
                        for observation in face_observations
                    ])
                )
                for emotion in EMOTION_ORDER
            }

            # Predict speech emotion for the same audio window
            speech_emotions = predict_speech_emotion(audio)

            # Fuse predictions
            fused_emotions, final_emotion = fuse_emotions(
                face_emotions,
                speech_emotions
            )

            record = {
                "timestamp": datetime.now().isoformat(),
                "window_start": audio_start,
                "window_end": audio_end,
                "face": face_emotions,
                "speech": speech_emotions,
                "fused": fused_emotions,
                "predicted_emotion": final_emotion
            }

            records.append(record)

            # Save all records after every chunk
            with open(
                OUTPUT_FILE,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    records,
                    file,
                    indent=4
                )

            print("\nFace emotion:",
                  max(face_emotions, key=face_emotions.get))

            print("Speech emotion:",
                  max(speech_emotions, key=speech_emotions.get))

            print("Fused emotion:", final_emotion)

            print(
                "Fusion confidence:",
                f"{fused_emotions[final_emotion] * 100:.2f}%"
            )

            print("Results saved successfully.")
            print("----------------------------------")

    except KeyboardInterrupt:

        print("\nFusion stopped by user.")

    finally:

        camera.release()
        cv2.destroyAllWindows()
        sd.stop()

        print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
