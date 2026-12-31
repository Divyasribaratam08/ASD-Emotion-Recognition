
import cv2
import json
import time
import numpy as np
import sounddevice as sd
import torch

from pathlib import Path
from datetime import datetime
from fer.fer import FER
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from behavior.integration import extract_pose, predict_behavior


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / "multimodal_fusion.json"

MODEL_NAME = "Dpngtm/wav2vec2-emotion-recognition"

SAMPLE_RATE = 16000
CHUNK_DURATION = 3

EMOTION_ORDER = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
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
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
speech_model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME)
speech_model.eval()

print("All three modality models are ready!")


# --------------------------------------------------
# NORMALIZE PROBABILITIES
# --------------------------------------------------

def normalize_probabilities(probabilities):

    if probabilities is None:
        return None

    result = {
        emotion: max(0.0, float(probabilities.get(emotion, 0.0)))
        for emotion in EMOTION_ORDER
    }

    total = sum(result.values())

    if total <= 0:
        return None

    return {
        emotion: value / total
        for emotion, value in result.items()
    }


# --------------------------------------------------
# SPEECH PREDICTION
# --------------------------------------------------

def predict_speech_emotion(audio):

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = speech_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    result = {
        emotion: 0.0
        for emotion in EMOTION_ORDER
    }

    for index, probability in enumerate(probabilities):

        model_label = speech_model.config.id2label[index].lower()
        emotion = EMOTION_MAPPING.get(model_label)

        if emotion:
            result[emotion] += float(probability.item())

    return normalize_probabilities(result)


# --------------------------------------------------
# FACE PREDICTION
# --------------------------------------------------

def predict_face_emotion(frame):

    detections = face_detector.detect_emotions(frame)

    if not detections:
        return None

    detection = max(
        detections,
        key=lambda item: item["box"][2] * item["box"][3]
    )

    return normalize_probabilities(detection["emotions"])


# --------------------------------------------------
# THREE-MODALITY FUSION
# --------------------------------------------------

def fuse_emotions(face, speech, behavior):

    available = {
        "face": face,
        "speech": speech,
        "behavior": behavior
    }

    available = {
        name: normalize_probabilities(values)
        for name, values in available.items()
        if values is not None
    }

    if not available:
        return None, None

    fused = {}

    for emotion in EMOTION_ORDER:

        fused[emotion] = sum(
            values[emotion]
            for values in available.values()
        ) / len(available)

    predicted_emotion = max(fused, key=fused.get)

    return fused, predicted_emotion


# --------------------------------------------------
# DISPLAY WEBCAM INFORMATION
# --------------------------------------------------

def display_status(frame, face, speech, behavior, fusion):

    overlay = frame.copy()

    # Dark background for readable text
    cv2.rectangle(
        overlay,
        (10, 10),
        (430, 190),
        (0, 0, 0),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.55,
        frame,
        0.45,
        0
    )

    lines = [
        ("FACE: " + face, (0, 255, 0)),
        ("SPEECH: " + speech, (255, 255, 0)),
        ("BODY: " + behavior, (0, 200, 255)),
        ("FUSION: " + fusion, (0, 0, 255))
    ]

    y = 45

    for message, color in lines:

        cv2.putText(
            frame,
            message,
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

        y += 40

    cv2.putText(
        frame,
        "Press Q to stop",
        (25, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    return frame


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam.")

    print("\nTHREE-MODALITY EMOTION FUSION STARTED")
    print("Face + Speech + Behaviour")
    print("Speak naturally and remain visible to the camera.")
    print("Press Q to stop.\n")

    records = []

    # Latest completed predictions
    latest_face = "Waiting..."
    latest_speech = "Waiting..."
    latest_behavior = "Waiting..."
    latest_fusion = "Waiting..."

    try:

        while True:

            print("\nRecording audio for 3 seconds...")

            audio_start = time.time()

            recording = sd.rec(
                int(CHUNK_DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32"
            )

            face_observations = []
            pose_sequence = []

            # ------------------------------------------
            # COLLECT CAMERA AND BODY DATA
            # ------------------------------------------

            while time.time() - audio_start < CHUNK_DURATION:

                ret, frame = camera.read()

                if not ret:
                    print("Unable to read webcam frame.")
                    break

                # FACE PREDICTION
                face_emotions = predict_face_emotion(frame)

                if face_emotions is not None:

                    face_observations.append(face_emotions)

                    latest_face = max(
                        face_emotions,
                        key=face_emotions.get
                    )

                else:
                    latest_face = "Not detected"

                # BODY POSE COLLECTION
                points = extract_pose(frame)
                pose_sequence.append(points)

                # DISPLAY ALL MODALITIES
                display_frame = display_status(
                    frame,
                    latest_face,
                    latest_speech,
                    latest_behavior,
                    latest_fusion
                )

                cv2.imshow(
                    "Face + Speech + Behaviour Fusion",
                    display_frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

            # ------------------------------------------
            # AUDIO PROCESSING
            # ------------------------------------------

            sd.wait()

            audio_end = time.time()
            audio = recording.flatten()

            if not np.isfinite(audio).all():
                print("Invalid audio. Skipping this window.")
                continue

            if np.max(np.abs(audio)) < 0.001:
                print("No audible input. Skipping this window.")
                continue

            # ------------------------------------------
            # FACE PROBABILITIES
            # ------------------------------------------

            face_emotions = None

            if face_observations:

                face_emotions = {
                    emotion: float(np.mean([
                        observation[emotion]
                        for observation in face_observations
                    ]))
                    for emotion in EMOTION_ORDER
                }

                face_emotions = normalize_probabilities(
                    face_emotions
                )

            # ------------------------------------------
            # SPEECH PREDICTION
            # ------------------------------------------

            speech_emotions = predict_speech_emotion(audio)

            # ------------------------------------------
            # BEHAVIOUR PREDICTION
            # ------------------------------------------

            behavior_emotions = predict_behavior(pose_sequence)

            # ------------------------------------------
            # THREE-MODALITY FUSION
            # ------------------------------------------

            fused_emotions, final_emotion = fuse_emotions(
                face_emotions,
                speech_emotions,
                behavior_emotions
            )

            if fused_emotions is None:
                print("No valid modality predictions. Skipping window.")
                continue

            # ------------------------------------------
            # UPDATE LATEST PREDICTIONS
            # ------------------------------------------

            latest_face = (
                max(face_emotions, key=face_emotions.get)
                if face_emotions else "Not detected"
            )

            latest_speech = (
                max(speech_emotions, key=speech_emotions.get)
                if speech_emotions else "Not available"
            )

            latest_behavior = (
                max(behavior_emotions, key=behavior_emotions.get)
                if behavior_emotions else "Not available"
            )

            latest_fusion = final_emotion

            # ------------------------------------------
            # MODALITIES USED
            # ------------------------------------------

            modalities_used = []

            if face_emotions is not None:
                modalities_used.append("face")

            if speech_emotions is not None:
                modalities_used.append("speech")

            if behavior_emotions is not None:
                modalities_used.append("behavior")

            # ------------------------------------------
            # SAVE JSON RESULTS
            # ------------------------------------------

            record = {
                "timestamp": datetime.now().isoformat(),
                "window_start": audio_start,
                "window_end": audio_end,
                "face": face_emotions,
                "speech": speech_emotions,
                "behavior": behavior_emotions,
                "modalities_used": modalities_used,
                "fused": fused_emotions,
                "predicted_emotion": final_emotion
            }

            records.append(record)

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

            # ------------------------------------------
            # TERMINAL OUTPUT
            # ------------------------------------------

            print("\n---------- PREDICTIONS ----------")

            print("Face:", latest_face)
            print("Speech:", latest_speech)
            print("Behaviour:", latest_behavior)

            print("Modalities used:", ", ".join(modalities_used))

            print("FINAL FUSED EMOTION:", latest_fusion)

            print(
                "Fusion confidence:",
                f"{fused_emotions[final_emotion] * 100:.2f}%"
            )

            print("Results saved:", OUTPUT_FILE)

            print("----------------------------------")

    except KeyboardInterrupt:

        print("\nFusion stopped by user.")

    finally:

        camera.release()
        cv2.destroyAllWindows()
        sd.stop()

        print("Output file:", OUTPUT_FILE)


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
