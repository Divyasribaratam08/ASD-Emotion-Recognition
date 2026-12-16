"""
================================================================================
  Multi-View Emotion Recognition from Body Pose  —  TRAINING  (v3)
  Architecture : View-Aware Middle Fusion A-STGCN
  Dataset      : MEED (front + left + right .mat files)
================================================================================

ARCHITECTURE OVERVIEW
─────────────────────
  Front MAT ──→ ┐
  Left  MAT ──→ ├── Shared A-STGCN Backbone (weight-shared across views)
  Right MAT ──→ ┘
                    ↓
              View-Specific Adapters   (small MLP per view — learns view bias)
                    ↓
           Cross-View Attention        (learns which view is most reliable per sample)
                    ↓
              FC Head → 7 emotions

WHY THIS DESIGN
───────────────
  • Shared backbone   → views learn common emotion patterns together (more data)
  • View adapters     → each view's perspective bias is corrected separately
  • Cross-view attn   → model learns front is most reliable, down-weights occluded views
  • Single-view mode  → at inference with webcam (front only), just use front branch

ALL v2 FIXES ARE INCLUDED:
  Full 24-edge graph | Confidence masking | 7 features | Label smoothing
  Proper class weights | 70/15/15 split | SE Attention | Cosine warmup
  Gradient clipping | Normalised adjacency
"""

# ─── Imports ──────────────────────────────────────────────────────────────────
import os, time, random
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device : {device}")

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
EMOTIONS    = ['A', 'D', 'F', 'H', 'N', 'SA', 'SU']
EMO_LABELS  = ['Anger', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sadness', 'Surprise']
N_CLASSES   = 7
N_JOINTS    = 25
N_FEATURES  = 7          # x, y, vel_x, vel_y, dist_nose, angle, accel_mag
TARGET_F    = 64
VIEW_IDS    = {'front': 0, 'left': 1, 'right': 2}

# ══════════════════════════════════════════════════════════════════════════════
#  SKELETON GRAPH — FULL 24 EDGES + NORMALISED ADJACENCY
# ══════════════════════════════════════════════════════════════════════════════
EDGES = [
    (0,1),(1,8),                            # torso spine
    (1,2),(2,3),(3,4),                      # right arm
    (1,5),(5,6),(6,7),                      # left arm
    (8,9),(9,10),(10,11),                   # right leg
    (8,12),(12,13),(13,14),                 # left leg
    (0,15),(15,17),(0,16),(16,18),          # face
    (14,19),(19,20),(14,21),                # left foot
    (11,22),(22,23),(11,24),                # right foot
]

# Left↔Right pairs for horizontal flip augmentation
SWAP_PAIRS = [(2,5),(3,6),(4,7),(9,12),(10,13),(11,14),
              (15,16),(17,18),(19,22),(20,23),(21,24)]

def build_adjacency(n=N_JOINTS):
    A = torch.eye(n)
    for i, j in EDGES:
        A[i,j] = A[j,i] = 1.0
    D = A.sum(1)
    D_inv_sqrt = torch.diag(D.pow(-0.5))
    return (D_inv_sqrt @ A @ D_inv_sqrt)   # normalised

# ══════════════════════════════════════════════════════════════════════════════
#  DATASET  — returns (features, label, view_id)
# ══════════════════════════════════════════════════════════════════════════════
class MEEDViewDataset(Dataset):
    """
    One dataset per .mat file.
    Returns: features (7,64,25), label (int 0–6), view_id (int 0/1/2)
    """
    def __init__(self, mat_file, view_name, is_train=True):
        assert view_name in VIEW_IDS, f"view_name must be one of {list(VIEW_IDS)}"
        self.is_train  = is_train
        self.view_id   = VIEW_IDS[view_name]
        self.samples   = []    # (skeleton_3xTx25, label)

        mat  = scipy.io.loadmat(mat_file)
        data = mat['coordinate_emotion']

        for label_idx, emo in enumerate(EMOTIONS):
            cell = data[emo][0, 0]              # (N_videos, 4)
            for i in range(cell.shape[0]):
                x_raw = cell[i, 1].astype(np.float32)   # (97, 25)
                y_raw = cell[i, 2].astype(np.float32)   # (97, 25)
                conf  = cell[i, 3].astype(np.float32)   # (97, 25)
                skel  = np.stack([x_raw, y_raw, conf], axis=0)  # (3, 97, 25)
                self.samples.append((skel, label_idx))

        self.labels = [s[1] for s in self.samples]
        print(f"  [{view_name:>5}] loaded {len(self.samples)} samples")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        skel, label = self.samples[idx]
        skel = skel.copy()                      # (3, T, 25)

        xy   = skel[:2].copy()                  # (2, T, 25)
        conf = skel[2]                          # (T, 25)

        # ── Confidence masking ────────────────────────────────────────────────
        mask = (conf > 0.1).astype(np.float32)  # 1=valid, 0=missing
        xy  *= mask[np.newaxis]

        # ── Spatial normalisation ─────────────────────────────────────────────
        neck    = xy[:, :, 1:2]
        xy     -= neck
        torso   = np.linalg.norm(xy[:, :, 1] - xy[:, :, 8], axis=0).mean() + 1e-6
        xy     /= torso

        # ── Augmentation (train only) ─────────────────────────────────────────
        if self.is_train:
            xy *= np.random.uniform(0.9, 1.1)   # scale
            if np.random.random() > 0.5:         # horizontal flip
                xy[0] *= -1
                for a, b in SWAP_PAIRS:
                    xy[:, :, [a, b]] = xy[:, :, [b, a]]
            # Temporal jitter ±5 frames
            s = np.random.randint(-5, 6)
            if s > 0:
                xy = np.concatenate([xy[:, s:], np.zeros((2,s,N_JOINTS))], axis=1)
            elif s < 0:
                xy = np.concatenate([np.zeros((2,-s,N_JOINTS)), xy[:, :s]], axis=1)
            # Gaussian noise
            xy += np.random.randn(*xy.shape).astype(np.float32) * 0.01

        # ── Temporal crop / pad ───────────────────────────────────────────────
        T = xy.shape[1]
        if T > TARGET_F:
            st = np.random.randint(0, T-TARGET_F) if self.is_train else (T-TARGET_F)//2
            xy = xy[:, st:st+TARGET_F, :]
        else:
            pad = np.zeros((2, TARGET_F-T, N_JOINTS), np.float32)
            xy  = np.concatenate([xy, pad], axis=1)

        # ── Feature engineering (7 channels) ─────────────────────────────────
        pos  = xy                                           # (2,T,25) x,y
        vel  = np.zeros_like(pos); vel[:,1:] = pos[:,1:] - pos[:,:-1]
        acc  = np.zeros_like(vel); acc[:,1:] = vel[:,1:] - vel[:,:-1]

        dist_nose  = np.linalg.norm(pos - pos[:,:,0:1], axis=0, keepdims=True)  # (1,T,25)
        angle      = np.arctan2(pos[1:2], pos[0:1] + 1e-6)                      # (1,T,25)
        accel_mag  = np.linalg.norm(acc, axis=0, keepdims=True)                  # (1,T,25)

        feat = np.concatenate([pos, vel, dist_nose, angle, accel_mag], axis=0).astype(np.float32)
        # feat shape: (7, 64, 25)

        return (torch.from_numpy(feat),
                torch.tensor(label, dtype=torch.long),
                torch.tensor(self.view_id, dtype=torch.long))


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

class AdaptiveGCN(nn.Module):
    def __init__(self, in_ch, out_ch, adj):
        super().__init__()
        self.PA   = nn.Parameter(adj.clone())
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        # x: (N, C, T, V)
        mt  = x.mean(2)                                     # (N,C,V)
        A   = self.PA + torch.softmax(mt.transpose(1,2) @ mt, dim=-1)
        x   = torch.einsum('nctv,nvw->nctw', x, A)
        return self.bn(self.conv(x))


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, ch//r), nn.ReLU(),
            nn.Linear(ch//r, ch), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(x.mean((2,3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ASTGCN_Block(nn.Module):
    def __init__(self, in_ch, out_ch, adj, stride=1):
        super().__init__()
        self.gcn  = AdaptiveGCN(in_ch, out_ch, adj)
        self.tcn  = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, (7,1), stride=(stride,1), padding=(3,0)),
            nn.BatchNorm2d(out_ch),
        )
        self.se   = SEBlock(out_ch)
        self.res  = (nn.Conv2d(in_ch, out_ch, 1, stride=(stride,1))
                     if in_ch != out_ch or stride != 1 else nn.Identity())
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        out = self.se(self.tcn(self.gcn(x)))
        return F.relu(self.drop(out) + self.res(x))


# ── Shared Backbone ────────────────────────────────────────────────────────────
class SharedBackbone(nn.Module):
    """
    4-block A-STGCN shared across all views.
    Extracts a 256-dim embedding per sample.
    """
    def __init__(self, adj, in_features=N_FEATURES):
        super().__init__()
        self.input_bn = nn.BatchNorm2d(in_features)
        self.l1 = ASTGCN_Block(in_features, 64,  adj)
        self.l2 = ASTGCN_Block(64,  128, adj, stride=2)
        self.l3 = ASTGCN_Block(128, 256, adj, stride=2)
        self.l4 = ASTGCN_Block(256, 256, adj)

    def forward(self, x):
        x = self.input_bn(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        return x.mean(dim=(2,3))   # (N, 256)


# ── View Adapter ───────────────────────────────────────────────────────────────
class ViewAdapter(nn.Module):
    """
    Small per-view MLP that corrects view-specific bias in the embedding.
    Learns: 'this is a left-view sample, adjust embedding accordingly'
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):
        return x + self.net(x)     # residual: adapter only learns the correction


# ── Cross-View Attention ───────────────────────────────────────────────────────
class CrossViewAttention(nn.Module):
    """
    Given embeddings from all 3 views, learns to weight them.
    Front view will typically get highest weight (better visibility).
    At inference with only 1 view available, the other 2 are zeroed/masked.

    Input:  stack of 3 view embeddings  (N, 3, 256)
    Output: single fused embedding      (N, 256)
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        # Attention scorer: maps each view embedding to a scalar score
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, view_embeds, view_mask=None):
        """
        view_embeds : (N, 3, 256)
        view_mask   : (N, 3) BoolTensor  True=available  (optional)
        """
        scores = self.scorer(view_embeds).squeeze(-1)      # (N, 3)
        if view_mask is not None:
            scores = scores.masked_fill(~view_mask, float('-inf'))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)   # (N, 3, 1)
        fused   = (weights * view_embeds).sum(dim=1)            # (N, 256)
        return self.layer_norm(fused)


# ── Full Multi-View Model ──────────────────────────────────────────────────────
class MultiViewEmotionGCN(nn.Module):
    """
    Complete multi-view model.

    Training : receives all 3 views in each batch
    Inference: can run with 1, 2, or 3 views (missing ones are masked)
    """
    def __init__(self, adj):
        super().__init__()
        self.backbone = SharedBackbone(adj)

        # One adapter per view
        self.adapters = nn.ModuleDict({
            'front': ViewAdapter(),
            'left' : ViewAdapter(),
            'right': ViewAdapter(),
        })

        self.cross_view_attn = CrossViewAttention()

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x_front, x_left=None, x_right=None):
        """
        x_front : (N, 7, 64, 25)  — always required
        x_left  : (N, 7, 64, 25)  — optional (None at webcam inference)
        x_right : (N, 7, 64, 25)  — optional
        Returns : logits (N, 7)
        """
        N = x_front.size(0)
        view_embeds = []
        view_mask   = []

        # Front (always available)
        e_front = self.adapters['front'](self.backbone(x_front))
        view_embeds.append(e_front)
        view_mask.append(torch.ones(N, dtype=torch.bool, device=x_front.device))

        # Left
        if x_left is not None:
            e_left = self.adapters['left'](self.backbone(x_left))
            view_embeds.append(e_left)
            view_mask.append(torch.ones(N, dtype=torch.bool, device=x_front.device))
        else:
            view_embeds.append(torch.zeros(N, 256, device=x_front.device))
            view_mask.append(torch.zeros(N, dtype=torch.bool, device=x_front.device))

        # Right
        if x_right is not None:
            e_right = self.adapters['right'](self.backbone(x_right))
            view_embeds.append(e_right)
            view_mask.append(torch.ones(N, dtype=torch.bool, device=x_front.device))
        else:
            view_embeds.append(torch.zeros(N, 256, device=x_front.device))
            view_mask.append(torch.zeros(N, dtype=torch.bool, device=x_front.device))

        # Stack → (N, 3, 256)
        stack = torch.stack(view_embeds, dim=1)
        mask  = torch.stack(view_mask,   dim=1)    # (N, 3)

        fused  = self.cross_view_attn(stack, mask)
        return self.classifier(fused)

    def forward_single_view(self, x, view_name='front'):
        """Convenience method for webcam real-time inference (front only)."""
        e = self.adapters[view_name](self.backbone(x))
        e = self.cross_view_attn(e.unsqueeze(1),
                                  torch.ones(x.size(0),1,dtype=torch.bool,device=x.device))
        return self.classifier(e)


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-VIEW BATCH COLLATOR
# ══════════════════════════════════════════════════════════════════════════════
class MultiViewBatchSampler:
    """
    Combines ConcatDataset (all 3 views) and reorganises each batch so that
    for every sample we have its view_id, enabling the model to route
    each feature tensor to the correct view branch.

    Since samples from all views are in the same DataLoader, we separate them
    by view_id inside the training loop.
    """
    pass   # handled in training loop below — see build_view_batch()


def build_view_batch(batch):
    """
    Collate function: splits a mixed-view batch into per-view tensors.
    batch: list of (feat, label, view_id)
    Returns: (feat_front, feat_left, feat_right, labels_all)
    """
    feats, labels, view_ids = zip(*batch)
    feats     = torch.stack(feats)       # (N, 7, 64, 25)
    labels    = torch.stack(labels)      # (N,)
    view_ids  = torch.stack(view_ids)    # (N,)

    # Separate by view
    front_mask = (view_ids == 0)
    left_mask  = (view_ids == 1)
    right_mask = (view_ids == 2)

    feat_front = feats[front_mask] if front_mask.any() else None
    feat_left  = feats[left_mask]  if left_mask.any()  else None
    feat_right = feats[right_mask] if right_mask.any() else None

    return feat_front, feat_left, feat_right, labels, front_mask, left_mask, right_mask


# ══════════════════════════════════════════════════════════════════════════════
#  LOSS
# ══════════════════════════════════════════════════════════════════════════════
class LabelSmoothingCE(nn.Module):
    def __init__(self, class_counts, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        counts  = torch.tensor(class_counts, dtype=torch.float)
        w       = 1.0 / counts
        w       = w / w.sum() * len(counts)
        self.register_buffer('weights', w.to(device))

    def forward(self, pred, target):
        lp   = F.log_softmax(pred, dim=1)
        nll  = F.nll_loss(lp, target, weight=self.weights)
        sm   = -lp.mean(dim=1).mean()
        return (1 - self.smoothing) * nll + self.smoothing * sm


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def cosine_warmup(optimizer, warmup, total):
    def fn(ep):
        if ep < warmup: return (ep+1) / warmup
        p = (ep - warmup) / (total - warmup)
        return 0.5 * (1 + np.cos(np.pi * p))
    return optim.lr_scheduler.LambdaLR(optimizer, fn)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = correct = total = 0

    for batch in loader:
        f_front, f_left, f_right, labels, m_f, m_l, m_r = build_view_batch(batch)
        labels = labels.to(device)

        # ── Forward: run each view independently, then fuse ──────────────────
        # We process each view through the backbone and accumulate a (N,3,256)
        # stack aligned to original batch order
        N = labels.size(0)
        view_embeds = torch.zeros(N, 3, 256, device=device)
        view_mask   = torch.zeros(N, 3, dtype=torch.bool, device=device)

        if f_front is not None:
            ef = model.adapters['front'](model.backbone(f_front.to(device)))
            view_embeds[m_f, 0] = ef
            view_mask[m_f, 0]   = True

        if f_left is not None:
            el = model.adapters['left'](model.backbone(f_left.to(device)))
            view_embeds[m_l, 1] = el
            view_mask[m_l, 1]   = True

        if f_right is not None:
            er = model.adapters['right'](model.backbone(f_right.to(device)))
            view_embeds[m_r, 2] = er
            view_mask[m_r, 2]   = True

        fused  = model.cross_view_attn(view_embeds, view_mask)
        logits = model.classifier(fused)

        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * N
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += N

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(model, loader, tta=True):
    model.eval()
    all_preds, all_tgts = [], []

    for batch in loader:
        f_front, f_left, f_right, labels, m_f, m_l, m_r = build_view_batch(batch)
        N = labels.size(0)

        def run_forward():
            ve = torch.zeros(N, 3, 256, device=device)
            vm = torch.zeros(N, 3, dtype=torch.bool, device=device)
            if f_front is not None:
                ve[m_f,0] = model.adapters['front'](model.backbone(f_front.to(device)))
                vm[m_f,0] = True
            if f_left is not None:
                ve[m_l,1] = model.adapters['left'](model.backbone(f_left.to(device)))
                vm[m_l,1] = True
            if f_right is not None:
                ve[m_r,2] = model.adapters['right'](model.backbone(f_right.to(device)))
                vm[m_r,2] = True
            return torch.softmax(model.classifier(model.cross_view_attn(ve, vm)), 1)

        out1 = run_forward()

        if tta:
            # Flip augmentation for TTA
            def flip(t):
                if t is None: return None
                tf = t.clone()
                tf[:, 0] *= -1
                for a, b in SWAP_PAIRS:
                    tf[:, :, :, [a,b]] = tf[:, :, :, [b,a]]
                return tf
            f_front_f = flip(f_front)
            f_left_f  = flip(f_left)
            f_right_f = flip(f_right)

            ve2 = torch.zeros(N, 3, 256, device=device)
            vm2 = torch.zeros(N, 3, dtype=torch.bool, device=device)
            if f_front_f is not None:
                ve2[m_f,0] = model.adapters['front'](model.backbone(f_front_f.to(device)))
                vm2[m_f,0] = True
            if f_left_f is not None:
                ve2[m_l,1] = model.adapters['left'](model.backbone(f_left_f.to(device)))
                vm2[m_l,1] = True
            if f_right_f is not None:
                ve2[m_r,2] = model.adapters['right'](model.backbone(f_right_f.to(device)))
                vm2[m_r,2] = True
            out2 = torch.softmax(model.classifier(model.cross_view_attn(ve2, vm2)), 1)
            out1 = (out1 + out2) / 2

        preds = out1.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_tgts.extend(labels.numpy())

    acc = sum(p==t for p,t in zip(all_preds, all_tgts)) / len(all_tgts)
    return acc, all_preds, all_tgts


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTS
# ══════════════════════════════════════════════════════════════════════════════
def plot_cm(tgts, preds, title, path):
    cm = confusion_matrix(tgts, preds)
    cm_n = cm.astype(float) / cm.sum(1, keepdims=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm_n, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=EMO_LABELS, yticklabels=EMO_LABELS)
    plt.title(title); plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()


def plot_curves(train_accs, val_accs, train_losses, save_dir):
    plt.figure(figsize=(14,4))
    plt.subplot(1,2,1)
    plt.plot(train_accs, label='Train'); plt.plot(val_accs, label='Val')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy Curves')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── CONFIG ──────────────────────────────────────────────────────────────
    MAT = {
        'front': '/content/front_coordinate_emotion.mat',
        'left' : '/content/left_coordinate_emotion.mat',
        'right': '/content/right_coordinate_emotion.mat',
    }
    SAVE_DIR  = '/content/multiview_model'
    EPOCHS    = 150
    BATCH     = 48     # larger batch benefits multi-view training
    LR        = 1e-3
    WARMUP    = 15
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ── Build Datasets ───────────────────────────────────────────────────────
    print("\nLoading datasets...")
    train_sets, val_sets, test_sets = [], [], []
    all_labels = []

    for view, path in MAT.items():
        assert os.path.exists(path), f"File not found: {path}"
        ds_tr = MEEDViewDataset(path, view, is_train=True)
        ds_te = MEEDViewDataset(path, view, is_train=False)

        labels = np.array(ds_tr.labels)
        idx    = np.arange(len(ds_tr))

        # Stratified 70 / 15 / 15
        tr_idx, tmp = train_test_split(idx, test_size=0.30,
                                       stratify=labels, random_state=SEED)
        va_idx, te_idx = train_test_split(tmp, test_size=0.50,
                                          stratify=labels[tmp], random_state=SEED)

        train_sets.append(torch.utils.data.Subset(ds_tr, tr_idx))
        val_sets.append(torch.utils.data.Subset(ds_te, va_idx))
        test_sets.append(torch.utils.data.Subset(ds_te, te_idx))
        all_labels.extend(labels[tr_idx].tolist())

    train_ds = ConcatDataset(train_sets)
    val_ds   = ConcatDataset(val_sets)
    test_ds  = ConcatDataset(test_sets)

    print(f"\nTotal samples → train:{len(train_ds)}  val:{len(val_ds)}  test:{len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False,
                              num_workers=2, pin_memory=True)

    # ── Model ────────────────────────────────────────────────────────────────
    adj   = build_adjacency().to(device)
    model = MultiViewEmotionGCN(adj).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,}")

    # ── Loss + Optimiser ─────────────────────────────────────────────────────
    class_counts = [all_labels.count(i) for i in range(N_CLASSES)]
    print(f"Train class dist: { {EMO_LABELS[i]: c for i,c in enumerate(class_counts)} }")

    criterion = LabelSmoothingCE(class_counts, smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = cosine_warmup(optimizer, WARMUP, EPOCHS)

    # ── Training Loop ────────────────────────────────────────────────────────
    best_val_acc = 0.0
    train_accs, val_accs, train_losses = [], [], []
    best_path = os.path.join(SAVE_DIR, 'best_multiview.pth')

    print(f"\n{'─'*65}")
    print(f"  Starting multi-view training  ({EPOCHS} epochs, batch={BATCH})")
    print(f"{'─'*65}")

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer)
        val_acc, _, _   = evaluate_epoch(model, val_loader, tta=False)  # fast during training
        scheduler.step()

        train_accs.append(tr_acc); val_accs.append(val_acc)
        train_losses.append(tr_loss)

        flag = ''
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'adj': adj.cpu(),
            }, best_path)
            flag = '  ← best'

        print(f"  Ep {epoch:3d}/{EPOCHS} | "
              f"Loss {tr_loss:.4f} | Tr {tr_acc:.4f} | "
              f"Val {val_acc:.4f} | "
              f"LR {scheduler.get_last_lr()[0]:.5f} | "
              f"{time.time()-t0:.1f}s{flag}")

    # ── Final Test Evaluation ────────────────────────────────────────────────
    print(f"\n{'═'*65}")
    print("  FINAL TEST EVALUATION (with TTA)")
    print(f"{'═'*65}")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])

    test_acc, test_preds, test_tgts = evaluate_epoch(model, test_loader, tta=True)

    print(f"\n  Best Val Acc : {best_val_acc*100:.2f}%")
    print(f"  Test Acc     : {test_acc*100:.2f}%")
    print()
    print(classification_report(test_tgts, test_preds, target_names=EMO_LABELS))

    # ── Save plots ───────────────────────────────────────────────────────────
    plot_cm(test_tgts, test_preds,
            'Confusion Matrix — Multi-View Fusion (Test Set)',
            os.path.join(SAVE_DIR, 'confusion_multiview.png'))
    plot_curves(train_accs, val_accs, train_losses, SAVE_DIR)

    print(f"\n  Model saved to : {best_path}")
    print(f"  Plots saved to : {SAVE_DIR}/")


if __name__ == '__main__':
    main()