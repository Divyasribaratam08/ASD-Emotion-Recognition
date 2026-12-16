"""
It is a simple program for creating skeleton-like model on realtime using computer vision.
"""


import cv2
import os


# ---------- PATHS ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(BASE_DIR), "Models", "openpose")

protoFile   = os.path.join(MODEL_DIR, "pose_deploy.prototxt")
weightsFile = os.path.join(MODEL_DIR, "pose_iter_584000.caffemodel")


# ---------- PAIRS ----------
nPoints = 25

POSE_PAIRS = [
    (0, 1),     # Nose - Neck
    (1, 2), (2, 3), (3, 4),     # Right arm
    (1, 5), (5, 6), (6, 7),     # Left arm
    (1, 8),     # Neck - Mid-hip
    (8, 9), (9,10), (10,11),    # Right leg
    (8,12), (12,13), (13,14),   # Left leg
    (0,15), (15,17),    # Nose - R eye - R ear
    (0,16), (16,18),    # Nose - L eye - L ear
    (14,19), (19,20), (20,21),  # Left ankle -> L big toe -> L small toe -> L heel
    (11,22), (22,23), (23,24)   # Right ankle -> R big toe -> R small toe -> R heel
]

# ---------- LOAD NETWORK ---------
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)


# ---------- WEBCAM LOOP ----------
cap = cv2.VideoCapture(0)
inWidth, inHeight = 240, 240   # Resolution
threshold = 0.1

while True:
    hasFrame, frame = cap.read()
    if not hasFrame:
        break

    frameWidth  = frame.shape[1]
    frameHeight = frame.shape[0]

    blob = cv2.dnn.blobFromImage(
        frame, 1.0 / 255, (inWidth, inHeight),
        (0, 0, 0), swapRB=False, crop=False
    )
    net.setInput(blob)
    out = net.forward()
    H, W = out.shape[2], out.shape[3]

    # store (x, y, conf) or None
    points = []
    for i in range(nPoints):
        probMap = out[0, i, :, :]
        minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)

        x = int(frameWidth * point[0] / W)
        y = int(frameHeight * point[1] / H)

        if prob > threshold:
            cv2.circle(frame, (x, y), 4, (0, 255, 255), thickness=-1)
            cv2.putText(frame, str(i), (x+2, y-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                        lineType=cv2.LINE_AA)
            points.append((x, y, prob))
        else:
            points.append(None)

    # draw skeleton
    for a, b in POSE_PAIRS:
        if points[a] and points[b]:
            cv2.line(frame,
                     (points[a][0], points[a][1]),
                     (points[b][0], points[b][1]),
                     (0, 255, 0), 2)

    cv2.imshow("BODY_25 Skeleton (0-24)", frame)

    key = cv2.waitKey(1)
    # ESC to exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
