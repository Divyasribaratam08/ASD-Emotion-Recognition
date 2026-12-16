"""
================================================================================
  Real-Time Emotion Recognition  —  INFERENCE  (v3)
  Uses: MultiViewEmotionGCN  trained on all 3 views
  Input: Webcam (front view only)  →  forward_single_view('front')
================================================================================
"""

import cv2, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Models", "openpose")
EMO_MODEL = os.path.join(BASE_DIR, "Models", "pth", "best_multiview_v3.pth")
protoFile   = os.path.join(MODEL_DIR, "pose_deploy.prototxt")
weightsFile = os.path.join(MODEL_DIR, "pose_iter_584000.caffemodel")

# ── Constants ─────────────────────────────────────────────────────────────────
N_JOINTS    = 25
N_FEATURES  = 7
TARGET_F    = 64
THRESHOLD   = 0.1
IN_W, IN_H  = 240, 240
UPDATE_SEC  = 1.5

EMO_LABELS  = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sadness", "Surprise"]
EMO_COLORS  = {
    "Anger":   (0,0,255), "Disgust": (0,140,255), "Fear":    (0,255,255),
    "Happy":   (0,255,0), "Neutral": (255,255,0),  "Sadness": (255,0,0),
    "Surprise":(255,0,255)
}

POSE_PAIRS = [
    (0,1),(1,8),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),
    (8,9),(9,10),(10,11),(8,12),(12,13),(13,14),
    (0,15),(15,17),(0,16),(16,18),
    (14,19),(19,20),(14,21),(11,22),(22,23),(11,24)
]

EDGES = [
    (0,1),(1,8),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),
    (8,9),(9,10),(10,11),(8,12),(12,13),(13,14),
    (0,15),(15,17),(0,16),(16,18),
    (14,19),(19,20),(14,21),(11,22),(22,23),(11,24),
]
SWAP_PAIRS = [(2,5),(3,6),(4,7),(9,12),(10,13),(11,14),
              (15,16),(17,18),(19,22),(20,23),(21,24)]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITION  (must match training code exactly)
# ══════════════════════════════════════════════════════════════════════════════
def build_adjacency(n=N_JOINTS):
    A = torch.eye(n)
    for i,j in EDGES: A[i,j] = A[j,i] = 1.0
    D = A.sum(1)
    return torch.diag(D.pow(-0.5)) @ A @ torch.diag(D.pow(-0.5))

class AdaptiveGCN(nn.Module):
    def __init__(self, in_ch, out_ch, adj):
        super().__init__()
        self.PA = nn.Parameter(adj.clone())
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.bn   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        mt = x.mean(2)
        A  = self.PA + torch.softmax(mt.transpose(1,2) @ mt, dim=-1)
        x  = torch.einsum('nctv,nvw->nctw', x, A)
        return self.bn(self.conv(x))

class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch,ch//r),nn.ReLU(),nn.Linear(ch//r,ch),nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x.mean((2,3))).unsqueeze(-1).unsqueeze(-1)

class ASTGCN_Block(nn.Module):
    def __init__(self, in_ch, out_ch, adj, stride=1):
        super().__init__()
        self.gcn  = AdaptiveGCN(in_ch, out_ch, adj)
        self.tcn  = nn.Sequential(nn.ReLU(),
                                   nn.Conv2d(out_ch,out_ch,(7,1),stride=(stride,1),padding=(3,0)),
                                   nn.BatchNorm2d(out_ch))
        self.se   = SEBlock(out_ch)
        self.res  = (nn.Conv2d(in_ch,out_ch,1,stride=(stride,1))
                     if in_ch!=out_ch or stride!=1 else nn.Identity())
        self.drop = nn.Dropout(0.1)
    def forward(self, x):
        return F.relu(self.drop(self.se(self.tcn(self.gcn(x)))) + self.res(x))

class SharedBackbone(nn.Module):
    def __init__(self, adj):
        super().__init__()
        self.input_bn = nn.BatchNorm2d(N_FEATURES)
        self.l1 = ASTGCN_Block(N_FEATURES, 64,  adj)
        self.l2 = ASTGCN_Block(64,  128, adj, stride=2)
        self.l3 = ASTGCN_Block(128, 256, adj, stride=2)
        self.l4 = ASTGCN_Block(256, 256, adj)
    def forward(self, x):
        return self.l4(self.l3(self.l2(self.l1(self.input_bn(x))))).mean(dim=(2,3))

class ViewAdapter(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d),nn.ReLU(),
                                  nn.Dropout(0.2),nn.Linear(d,d))
    def forward(self, x): return x + self.net(x)

class CrossViewAttention(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,1))
        self.ln     = nn.LayerNorm(d)
    def forward(self, ve, mask=None):
        s = self.scorer(ve).squeeze(-1)
        if mask is not None: s = s.masked_fill(~mask, float('-inf'))
        w = torch.softmax(s,1).unsqueeze(-1)
        return self.ln((w*ve).sum(1))

class MultiViewEmotionGCN(nn.Module):
    def __init__(self, adj):
        super().__init__()
        self.backbone        = SharedBackbone(adj)
        self.adapters        = nn.ModuleDict({'front':ViewAdapter(),'left':ViewAdapter(),'right':ViewAdapter()})
        self.cross_view_attn = CrossViewAttention()
        self.classifier      = nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.4),nn.Linear(128,7))

    def forward_single_view(self, x, view='front'):
        """For webcam inference — front view only."""
        e  = self.adapters[view](self.backbone(x))
        fused = self.cross_view_attn(
            e.unsqueeze(1),
            torch.ones(x.size(0),1,dtype=torch.bool,device=x.device)
        )
        return self.classifier(fused)


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════════════════════════════════════
adj   = build_adjacency().to(device)
model = MultiViewEmotionGCN(adj).to(device)
ckpt  = torch.load(EMO_MODEL, map_location=device, weights_only=False)
ckpt['model_state_dict']['cross_view_attn.ln.weight'] = ckpt['model_state_dict'].pop('cross_view_attn.layer_norm.weight')
ckpt['model_state_dict']['cross_view_attn.ln.bias']   = ckpt['model_state_dict'].pop('cross_view_attn.layer_norm.bias')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print("Emotion model loaded.")

pose_net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)
print("OpenPose loaded.")

# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (matches training preprocessing exactly)
# ══════════════════════════════════════════════════════════════════════════════
def build_features(sequence):
    """
    sequence: list of (25, 3) arrays  [x, y, conf]
    Returns: FloatTensor (1, 7, 64, 25)  ready for model
    """
    if len(sequence) < 8:
        return None

    seq  = np.stack(sequence)           # (T, 25, 3)
    xy   = seq[..., :2].transpose(2,0,1)  # (2, T, 25)
    conf = seq[..., 2]                  # (T, 25)

    # Confidence mask
    mask = (conf > THRESHOLD).astype(np.float32)
    xy  *= mask[np.newaxis]

    # Spatial normalisation
    neck  = xy[:, :, 1:2]
    xy   -= neck
    torso = np.linalg.norm(xy[:, :, 1] - xy[:, :, 8], axis=0).mean() + 1e-6
    xy   /= torso

    # Temporal crop/pad
    T = xy.shape[1]
    if T > TARGET_F:
        s  = (T - TARGET_F) // 2
        xy = xy[:, s:s+TARGET_F, :]
    else:
        pad = np.zeros((2, TARGET_F-T, N_JOINTS), np.float32)
        xy  = np.concatenate([xy, pad], axis=1)

    # Features
    pos       = xy
    vel       = np.zeros_like(pos); vel[:,1:] = pos[:,1:] - pos[:,:-1]
    acc       = np.zeros_like(vel); acc[:,1:] = vel[:,1:] - vel[:,:-1]
    dist_nose = np.linalg.norm(pos - pos[:,:,0:1], axis=0, keepdims=True)
    angle     = np.arctan2(pos[1:2], pos[0:1]+1e-6)
    accel_mag = np.linalg.norm(acc, axis=0, keepdims=True)

    feat = np.concatenate([pos, vel, dist_nose, angle, accel_mag], axis=0).astype(np.float32)
    return torch.from_numpy(feat).unsqueeze(0).to(device)   # (1,7,64,25)


def predict_emotion(features):
    if features is None:
        return "no person", 0.0, np.zeros(7)
    with torch.no_grad():
        out1 = torch.softmax(model.forward_single_view(features, 'front'), dim=1)
        # TTA horizontal flip
        ff   = features.clone(); ff[:,0] *= -1
        for a,b in SWAP_PAIRS:
            ff[:,:,:,[a,b]] = ff[:,:,:,[b,a]]
        out2 = torch.softmax(model.forward_single_view(ff, 'front'), dim=1)
        prob = (out1 + out2) / 2
    idx  = prob.argmax(1).item()
    conf = prob[0, idx].item() # pyright: ignore[reportArgumentType]
    return EMO_LABELS[idx], conf, prob[0].cpu().numpy() # pyright: ignore[reportCallIssue, reportArgumentType]


# ══════════════════════════════════════════════════════════════════════════════
#  DRAW UI
# ══════════════════════════════════════════════════════════════════════════════
def draw_ui(frame, emotion, conf, probs):
    """Draws skeleton overlay + emotion bar chart on frame."""
    h, w = frame.shape[:2]
    color = EMO_COLORS.get(emotion, (255,255,255))

    # Emotion label
    cv2.putText(frame, f"{emotion}  {conf:.0%}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3, cv2.LINE_AA)

    # Mini probability bar chart (bottom-left)
    bar_x, bar_y = 15, h - 180
    bar_w_max, bar_h = 160, 18
    for i, (emo, p) in enumerate(zip(EMO_LABELS, probs)):
        bw = int(bar_w_max * p)
        by = bar_y + i * (bar_h + 4)
        c  = EMO_COLORS.get(emo, (200,200,200))
        cv2.rectangle(frame, (bar_x, by), (bar_x + bw, by + bar_h), c, -1)
        cv2.rectangle(frame, (bar_x, by), (bar_x + bar_w_max, by + bar_h), (180,180,180), 1)
        cv2.putText(frame, f"{emo[:3]} {p:.0%}", (bar_x + bar_w_max + 5, by + bar_h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220,220,220), 1)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam"); exit()

frame_buffer    = []
last_update     = time.time()
current_emotion = "Neutral"
current_conf    = 0.0
current_probs   = np.ones(7) / 7

print("Running... Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    H, W = frame.shape[:2]

    # ── OpenPose inference ────────────────────────────────────────────────────
    blob = cv2.dnn.blobFromImage(frame, 1.0/255, (IN_W, IN_H),
                                  (0,0,0), swapRB=False, crop=False)
    pose_net.setInput(blob)
    out = pose_net.forward()

    points = []
    for i in range(N_JOINTS):
        pm = out[0, i]
        _, prob, _, pt = cv2.minMaxLoc(pm)
        x = int(W * pt[0] / out.shape[3])
        y = int(H * pt[1] / out.shape[2])
        if prob > THRESHOLD:
            points.append([x, y, float(prob)])
            cv2.circle(frame, (x,y), 5, (0,255,255), -1)
        else:
            points.append([0, 0, 0.0])

    # Draw skeleton
    for a, b in POSE_PAIRS:
        if points[a][2] > THRESHOLD and points[b][2] > THRESHOLD:
            cv2.line(frame,
                     tuple(map(int, points[a][:2])),
                     tuple(map(int, points[b][:2])),
                     (0,200,0), 2)

    # Buffer
    frame_buffer.append(np.array(points, dtype=np.float32))

    # Predict
    now = time.time()
    if now - last_update >= UPDATE_SEC and len(frame_buffer) >= 8:
        feats = build_features(frame_buffer[-TARGET_F*2:])
        current_emotion, current_conf, current_probs = predict_emotion(feats)
        frame_buffer = frame_buffer[-(TARGET_F//2):]
        last_update  = now

    # Draw UI
    frame = draw_ui(frame, current_emotion, current_conf, current_probs)
    cv2.imshow("Emotion Recognition (Multi-View Model)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()