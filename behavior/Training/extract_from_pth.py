# My Code (without Claude)

import cv2
import os
import time
import numpy as np
from scipy.io import savemat
import torch
import torch.nn as nn
import torch.nn.functional as F

# ────────────────────────────────────────────────
# PATHS
# ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(BASE_DIR), "Models", "openpose")
EMO_MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), "Models", "pth", "best_front_70.pth")

protoFile   = os.path.join(MODEL_DIR, "pose_deploy.prototxt")
weightsFile = os.path.join(MODEL_DIR, "pose_iter_584000.caffemodel")

OUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "Dataset", "realtime_pose")
os.makedirs(OUT_DIR, exist_ok=True)

# ────────────────────────────────────────────────
# CONSTANTS
# ────────────────────────────────────────────────
nPoints = 25
threshold = 0.1
inWidth, inHeight = 368, 368          # better resolution than 240×240 for OpenPose
target_frames = 64
update_interval = 1.5                 # seconds

EMO_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]

POSE_PAIRS = [
    (0,1), (1,2), (2,3), (3,4),     # head + right arm
    (1,5), (5,6), (6,7),             # left arm
    (1,8), (8,9), (9,10),(10,11),   # right leg
    (8,12),(12,13),(13,14),         # left leg
    (0,15),(15,17), (0,16),(16,18), # ears
    (14,19),(19,20),(20,21),        # left foot
    (11,22),(22,23),(23,24)         # right foot
]

# https://pmc.ncbi.nlm.nih.gov/articles/PMC10516935/#Sec1
#  
# it is the website which contains 25 keypoints dataset of the 7 emotions
# i have prepaired the data points extraction and real time skeleton formation code
# i will give to you
# first you understand all the things and ask me if you have any doubts

# ────────────────────────────────────────────────
# MODEL DEFINITIONS
# ────────────────────────────────────────────────

class AdaptiveGCN(nn.Module):
    def __init__(self, in_ch, out_ch, adj):
        super().__init__()
        self.PA = nn.Parameter(adj.clone())
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.soft = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: (N,C,T,V)
        mean_t = x.mean(dim=2)                  # (N,C,V)
        A = self.PA + self.soft(torch.matmul(mean_t.transpose(1,2), mean_t))
        x = torch.einsum('nctv,nvw->nctw', x, A)
        return self.conv(x)


class ASTGCN_Block(nn.Module):
    def __init__(self, in_ch, out_ch, adj, stride=1):
        super().__init__()
        self.gcn = AdaptiveGCN(in_ch, out_ch, adj)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, (7,1), stride=(stride,1), padding=(3,0)),
            nn.BatchNorm2d(out_ch)
        )
        self.res = nn.Conv2d(in_ch, out_ch, 1, stride=(stride,1)) if in_ch != out_ch or stride != 1 else nn.Identity()

    def forward(self, x):
        return F.relu(self.tcn(self.gcn(x)) + self.res(x))


class FinalModel(nn.Module):
    def __init__(self, adj):
        super().__init__()
        self.l1 = ASTGCN_Block(5, 64, adj)
        self.l2 = ASTGCN_Block(64, 128, adj, stride=2)
        self.l3 = ASTGCN_Block(128, 256, adj, stride=2)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 7)
        )

    def forward(self, x):
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = x.mean(dim=(2,3))   # global average pooling over T and V
        return self.fc(x)


# ────────────────────────────────────────────────
# LOAD EVERYTHING
# ────────────────────────────────────────────────

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create adjacency matrix
A = torch.eye(25)
edges = [
    (0,1), (1,2),(2,3),(3,4), (1,5),(5,6),(6,7),
    (1,8), (8,9),(9,10),(10,11), (8,12),(12,13),(13,14),
    (14,19),(19,20),(20,21), (11,22),(22,23),(23,24),
    (0,15),(15,17), (0,16),(16,18)
]
for i,j in edges:
    A[i,j] = A[j,i] = 1
A = A.to(device)

# Load model
emo_model = FinalModel(A).to(device)

checkpoint = torch.load(EMO_MODEL_PATH, map_location=device)
if 'model_state_dict' in checkpoint:
    emo_model.load_state_dict(checkpoint['model_state_dict'])
elif 'state_dict' in checkpoint:
    emo_model.load_state_dict(checkpoint['state_dict'])
else:
    emo_model.load_state_dict(checkpoint)  # raw state dict fallback

emo_model.eval()
print("Emotion model loaded successfully.")

# Load OpenPose
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# ────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────

swap_pairs = [(2,5),(3,6),(4,7),(9,12),(10,13),(11,14),(15,16),(17,18)]

def normalize_keypoints(kps):
    """ Very simple normalization: subtract neck (1), divide by torso length """
    if kps[1,2] < 0.1:  # neck confidence too low
        return kps[:,:2] * 0
    neck = kps[1,:2]
    head = kps[0,:2]
    torso_len = np.linalg.norm(kps[1,:2] - kps[8,:2]) + 1e-6
    kps_norm = (kps[:,:2] - neck) / torso_len
    return kps_norm


def build_features(sequence):
    """ sequence: (T,25,3) """
    if len(sequence) == 0:
        return None

    seq = np.stack(sequence)                    # (T,25,3)
    xy = seq[..., :2]                           # (T,25,2)
    conf = seq[..., 2:3]                        # (T,25,1)

    # Normalize each frame independently
    xy_norm = np.array([normalize_keypoints(f) for f in seq])

    # Velocity (simple first order)
    vel = np.zeros_like(xy_norm)
    vel[1:] = xy_norm[1:] - xy_norm[:-1]

    # Distance to nose
    dist_nose = np.linalg.norm(xy_norm - xy_norm[:,0:1], axis=-1, keepdims=True)

    # Stack features → (5, T, 25)
    features = np.concatenate([xy_norm, vel, dist_nose], axis=-1).transpose(2,0,1)
    features = features.astype(np.float32)

    # Pad or crop to target_frames
    T = features.shape[1]
    if T > target_frames:
        start = (T - target_frames) // 2
        features = features[:, start:start+target_frames, :]
    else:
        pad = np.zeros((5, target_frames - T, 25), dtype=np.float32)
        features = np.concatenate([features, pad], axis=1)

    return torch.from_numpy(features).unsqueeze(0).to(device)


def predict_emotion(features):
    if features is None:
        return "no person"

    with torch.no_grad():
        # Normal
        out1 = torch.softmax(emo_model(features), dim=1)

        # Flipped version (TTA)
        feat_flip = features.clone()
        feat_flip[:, 0, :, :] *= -1                      # flip x
        for a, b in swap_pairs:
            feat_flip[:, :, :, [a,b]] = feat_flip[:, :, :, [b,a]]

        out2 = torch.softmax(emo_model(feat_flip), dim=1)

        prob = (out1 + out2) / 2
        idx = prob.argmax(1).item()
        conf = prob[0,idx].item() # pyright: ignore[reportArgumentType]

    return f"{EMO_LABELS[idx]} ({conf:.2f})" # pyright: ignore[reportArgumentType, reportCallIssue]


# ────────────────────────────────────────────────
# MAIN LOOP
# ────────────────────────────────────────────────

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

frame_buffer = []
last_update = time.time()
current_emotion = "neutral"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frameHeight, frameWidth = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1.0/255, (inWidth, inHeight),
                                 (0,0,0), swapRB=False, crop=False)
    net.setInput(blob)
    output = net.forward()

    points = []
    for i in range(nPoints):
        probMap = output[0, i, :, :]
        _, prob, _, point = cv2.minMaxLoc(probMap)

        x = int(frameWidth * point[0] / output.shape[3])
        y = int(frameHeight * point[1] / output.shape[2])

        if prob > threshold:
            points.append([x, y, prob])
            cv2.circle(frame, (x,y), 5, (0,255,255), -1)
            # cv2.putText(frame, str(i), (x+6,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        else:
            points.append([0, 0, 0])

    # Draw skeleton
    for a,b in POSE_PAIRS:
        if points[a][2] > threshold and points[b][2] > threshold:
            cv2.line(frame, tuple(map(int,points[a][:2])),
                           tuple(map(int,points[b][:2])),
                           (0,255,0), 2)

    # Show current emotion
    cv2.putText(frame, current_emotion,
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 255, 0), 3, cv2.LINE_AA)

    # Add to buffer
    frame_buffer.append(np.array(points))

    # Predict every `update_interval` seconds
    now = time.time()
    if now - last_update >= update_interval and len(frame_buffer) >= 8:
        features = build_features(frame_buffer[-target_frames*2:])  # take recent frames
        if features is not None:
            current_emotion = predict_emotion(features)

        # Optional: save last window
        # seq = np.stack(frame_buffer[-target_frames:])
        # savemat(os.path.join(OUT_DIR, f"pose_{int(now)}.mat"), {"pose": seq})

        frame_buffer = frame_buffer[-target_frames//2:]   # overlap a bit
        last_update = now

    cv2.imshow("Emotion from Pose", frame)

    if cv2.waitKey(1) & 0xFF == 27:   # ESC
        break

cap.release()
cv2.destroyAllWindows()