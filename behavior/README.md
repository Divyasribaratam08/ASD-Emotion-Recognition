# 🧠 Emotion Recognition from Body Pose
### Multi-View Adaptive Spatial-Temporal Graph Convolutional Network (MV-A-STGCN)

> Real-time human emotion recognition using body skeleton keypoints — no face required.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![OpenPose](https://img.shields.io/badge/OpenPose-1.7.0-green)
![Dataset](https://img.shields.io/badge/Dataset-MEED-orange)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-81.14%25-brightgreen)

---

## 📌 Overview

This project recognizes **7 human emotions** from **body pose alone** using a multi-view skeleton-based deep learning model. It uses the [MEED Dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC10516935/) — a multi-view emotional expressions dataset with 25 OpenPose keypoints captured from 3 camera angles.

The model is trained on Google Colab and deployed locally for **real-time webcam inference** using OpenPose + PyTorch.

---

## 🎭 Emotions Detected

| Label | Emotion  |
|-------|----------|
| A     | Anger    |
| D     | Disgust  |
| F     | Fear     |
| H     | Happiness |
| N     | Neutral  |
| SA    | Sadness  |
| SU    | Surprise |

---

## 🏗️ Architecture — MV-A-STGCN

```
Front View (.mat) ──→ ┐
Left  View (.mat) ──→ ├──→ Shared A-STGCN Backbone (4 blocks)
Right View (.mat) ──→ ┘
                            ↓
                   View-Specific Adapters
                   (corrects per-view perspective bias)
                            ↓
                   Cross-View Attention
                   (learns to weight front > side views)
                            ↓
                      FC Head → 7 Emotions
```

### Key Components

- **Adaptive GCN** — learns dynamic joint relationships per sample (not fixed skeleton)
- **Temporal Conv (TCN)** — captures motion patterns across 64 frames
- **SE Attention** — squeeze-and-excitation weighting of temporal channels
- **Cross-View Attention** — fuses 3 camera views with learned reliability weights
- **View Adapters** — small MLPs that correct each view's perspective bias

---

## 📊 Dataset — MEED

| Property | Value |
|----------|-------|
| Source | [PMC10516935](https://pmc.ncbi.nlm.nih.gov/articles/PMC10516935/) |
| Actors | 22 (ages 19–24) |
| Emotions | 7 (6 + Neutral) |
| Views | 3 (Front, Left, Right) |
| Total Videos | 4,102 |
| Keypoints | 25 (OpenPose body model) |
| Frames/video | ~97 |
| Format | `.mat` files (x, y, confidence per keypoint) |

### MAT File Structure
```
coordinate_emotion          ← 1×1 MATLAB struct
├── A  → 190×4 cell         ← Anger   (190 videos)
├── D  → 197×4 cell         ← Disgust
├── F  → 207×4 cell         ← Fear
├── H  → 204×4 cell         ← Happiness
├── N  → 137×4 cell         ← Neutral
├── SA → 189×4 cell         ← Sadness
└── SU → 202×4 cell         ← Surprise

Each cell row: [filename | X(97×25) | Y(97×25) | Confidence(97×25)]
```

### 25 OpenPose Keypoints
```
0:Nose      1:Neck       2:RShoulder  3:RElbow    4:RWrist
5:LShoulder 6:LElbow     7:LWrist     8:MidHip
9:RHip      10:RKnee     11:RAnkle    12:LHip     13:LKnee    14:LAnkle
15:REye     16:LEye      17:REar      18:LEar
19:LBigToe  20:LSmallToe 21:LHeel
22:RBigToe  23:RSmallToe 24:RHeel
```

---

## ⚙️ Feature Engineering

Each keypoint gets **7 features** per frame:

| # | Feature | Description |
|---|---------|-------------|
| 1 | x | Normalized x coordinate (neck-centered, torso-scaled) |
| 2 | y | Normalized y coordinate |
| 3 | vel_x | Frame-to-frame x velocity |
| 4 | vel_y | Frame-to-frame y velocity |
| 5 | dist_nose | Distance from joint to nose |
| 6 | angle | Joint angle (atan2 of position) |
| 7 | accel_mag | Acceleration magnitude |

**Input tensor shape:** `(7, 64, 25)` → 7 features × 64 frames × 25 joints

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Best Val Accuracy | **81.14%** (epoch 129) |
| Test Accuracy | **75.81%** |
| Train/Val/Test Split | 70% / 15% / 15% (stratified) |
| Total Training Samples | 2,871 |

### Per-Class Performance (Test Set)

| Emotion  | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Anger    | 0.82      | 0.73   | 0.77     | 86      |
| Disgust  | 0.79      | 0.74   | 0.77     | 93      |
| Fear     | 0.75      | 0.66   | 0.70     | 96      |
| Happy    | 0.85      | 0.71   | 0.77     | 94      |
| Neutral  | 0.82      | 0.91   | 0.86     | 65      |
| Sadness  | 0.66      | 0.83   | 0.73     | 87      |
| Surprise | 0.69      | 0.78   | 0.73     | 95      |
| **Overall** | **0.77** | **0.76** | **0.76** | **616** |

---

## 🗂️ Project Structure

```
Major-Project/
│
├── Models/
│   ├── openpose/
│   │   ├── pose_deploy.prototxt          ← OpenPose config
│   │   └── pose_iter_584000.caffemodel   ← OpenPose weights
│   └── pth/
│       └── best_multiview.pth            ← Trained emotion model
│
├── Training/
│   ├── train_multiview_v3.py             ← Multi-view training script (Colab)
│   └── realtime_inference_v3.py          ← Real-time webcam inference (VS Code)
│
├── Dataset/
│   ├── front_coordinate_emotion.mat      ← Front view keypoints
│   ├── left_coordinate_emotion.mat       ← Left view keypoints
│   └── right_coordinate_emotion.mat      ← Right view keypoints
│
└── README.md
```

---

## 🚀 Setup & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/emotion-recognition-pose.git
cd emotion-recognition-pose
```

### 2. Install Dependencies
```bash
pip install torch torchvision opencv-python scipy numpy scikit-learn matplotlib seaborn
```

### 3. Download OpenPose Caffe Models
Download and place in `Models/openpose/`:
- `pose_deploy.prototxt` — [OpenPose GitHub](https://github.com/CMU-Perceptual-Computing-Lab/openpose)
- `pose_iter_584000.caffemodel` — [Download link](http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/body_25/pose_iter_584000.caffemodel)

### 4. Download MEED Dataset
Request access at [Zenodo — MEED Dataset](https://zenodo.org/record/8185369) and place the 3 `.mat` files in `Dataset/`.

---

## 🏋️ Training (Google Colab)

```python
# 1. Upload your 3 .mat files to /content/
# 2. Upload train_multiview_v3.py
# 3. Install dependencies
!pip install scipy scikit-learn seaborn

# 4. Run training (~2-3 hours on T4)
!python train_multiview_v3.py

# 5. Download the trained model
from google.colab import files
files.download('/content/multiview_model/best_multiview.pth')
```

**Training config:**
```python
EPOCHS   = 150
BATCH    = 48
LR       = 1e-3
WARMUP   = 15       # cosine warmup epochs
SPLIT    = 70/15/15 # train/val/test stratified
```

---

## 🎥 Real-Time Inference (VS Code / Local)

```bash
python Training/realtime_inference_v3.py
```

- Opens your webcam
- OpenPose extracts 25 body keypoints per frame
- Keypoints buffered over time → features built → model predicts
- Emotion label + confidence + probability bar chart shown on screen
- Press **ESC** to quit

### Inference Pipeline
```
Webcam Frame
    ↓
OpenPose (Caffe) → 25 keypoints (x, y, confidence)
    ↓
Preprocessing → normalize, build 7 features, pad to 64 frames
    ↓
MV-A-STGCN (front branch only) → logits
    ↓
TTA (+ horizontal flip) → averaged probabilities
    ↓
Emotion Label + Confidence displayed
```

---

## 🔧 Training vs Inference

| | Training (Colab) | Inference (VS Code) |
|--|--|--|
| Input | 3 `.mat` files | Webcam |
| Views | Front + Left + Right | Front only |
| Output | `best_multiview.pth` | Real-time emotion label |
| Hardware | T4/A100 GPU | CPU or local GPU |
| Duration | ~2–3 hours | Real-time |

---

## 📦 Dependencies

| Package | Version |
|---------|---------|
| Python | 3.8+ |
| PyTorch | 2.0+ |
| OpenCV | 4.x |
| SciPy | 1.x |
| NumPy | 1.x |
| scikit-learn | 1.x |
| Matplotlib | 3.x |
| Seaborn | 0.x |

---

## 📄 References

- **MEED Dataset:** Zhang et al., *"Multi-view emotional expressions dataset using 2D pose estimation"*, Scientific Data, 2023. [PMC Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC10516935/)
- **OpenPose:** Cao et al., *"OpenPose: Realtime Multi-Person 2D Pose Estimation"*, IEEE TPAMI, 2021.
- **ST-GCN:** Yan et al., *"Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition"*, AAAI, 2018.

---

## 📝 License

This project is for academic/research purposes. The MEED dataset is subject to its own license — see [Zenodo](https://zenodo.org/record/8185369) for details.
