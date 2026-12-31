from pathlib import Path
import numpy as np

MAIN_FILE = Path(__file__).with_name("main.py")

source = MAIN_FILE.read_text(encoding="utf-8-sig")

marker = "cap = cv2.VideoCapture(0)"
cut_position = source.find(marker)

if cut_position == -1:
    raise RuntimeError("Could not locate webcam loop in behavior/main.py")

namespace = {
    "__file__": str(MAIN_FILE),
    "__name__": "_asd_behavior_inference"
}

exec(
    compile(source[:cut_position], str(MAIN_FILE), "exec"),
    namespace
)

pose_net = namespace["pose_net"]
build_features = namespace["build_features"]
predict_emotion = namespace["predict_emotion"]

N_JOINTS = namespace["N_JOINTS"]
IN_W = namespace["IN_W"]
IN_H = namespace["IN_H"]
THRESHOLD = namespace["THRESHOLD"]
POSE_PAIRS = namespace["POSE_PAIRS"]
EMO_LABELS = namespace["EMO_LABELS"]


def extract_pose(frame):
    height, width = frame.shape[:2]

    blob = namespace["cv2"].dnn.blobFromImage(
        frame,
        1.0 / 255,
        (IN_W, IN_H),
        (0, 0, 0),
        swapRB=False,
        crop=False
    )

    pose_net.setInput(blob)
    output = pose_net.forward()

    points = []

    for i in range(N_JOINTS):
        probability_map = output[0, i]

        _, probability, _, point = namespace["cv2"].minMaxLoc(
            probability_map
        )

        x = int(width * point[0] / output.shape[3])
        y = int(height * point[1] / output.shape[2])

        if probability > THRESHOLD:
            points.append([x, y, float(probability)])
        else:
            points.append([0, 0, 0.0])

    return np.array(points, dtype=np.float32)


def predict_behavior(sequence):

    valid_frames = sum(
        np.any(frame[:, 2] > THRESHOLD)
        for frame in sequence
    )

    if valid_frames < 8:
        return None

    features = build_features(sequence)

    if features is None:
        return None

    label, confidence, probabilities = predict_emotion(features)

    return {
        EMO_LABELS[i].lower().replace("anger", "angry").replace(
            "sadness", "sad"
        ): float(probabilities[i])
        for i in range(7)
    }
