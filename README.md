# Vehicle Motion State Classification using Classical Machine Learning

> DS203 Course Project · Group 26 · IIT Bombay

A classical machine learning system that classifies vehicle motion states from consecutive video frames using hand-crafted spatial and temporal features — no deep learning or optical flow APIs used.

---

## Team

| Name | Roll No |
|---|---|
| Manvi Gupta | 24B0697 |
| Surhud Naik | 24B2111 |
| Khushi Aggarwal | 24B2171 |
| Arattrika Dey | 24B0404 |

---

## Problem Statement

Given pairs of consecutive frames from a dashcam-mounted vehicle, classify the vehicle's motion state into one of four categories:

| Class | Description |
|---|---|
| `AHEAD` | Vehicle moving forward |
| `HALTED` | Vehicle stationary |
| `SHARP-LEFT` | Vehicle turning sharply left |
| `SHARP-RIGHT` | Vehicle turning sharply right |

**Constraint:** Only classical ML techniques allowed — no deep learning, no pre-built optical flow APIs.

---

## Dataset

> The raw dataset is not included in this repository due to its size (~6.2 GB).

### What the Dataset Contained

- **21 video segments** (folders `0000` to `0020`) captured from a forward-facing dashcam mounted on a vehicle
- **8,008 raw PNG frames** across all segments, each at full resolution (~890 KB per frame)
- **7,903 usable labeled frame pairs** after pairing consecutive frames for feature extraction
- **Manual annotations** stored in `Processed_Video_Labels3.xlsx` — each frame labeled with one of the four motion states by human annotators
- **Class distribution** was severely imbalanced:
  - `AHEAD`: 5,990 frames (75.8%)
  - `HALTED`: 1,192 frames (15.1%)
  - `SHARP-RIGHT`: 465 frames (5.9%)
  - `SHARP-LEFT`: 340 frames (4.3%)

---

## Pipeline

The project follows an 8-step pipeline:

```
Step 1  →  Feature Extraction          (46 raw features from frame pairs)
Step 2  →  Temporal Feature Engineering (7 causal rolling features added)
Step 3  →  Train/Test Split + SMOTE    (80/20 stratified, class balancing)
Step 4  →  Model Training & Comparison (5 models, single split)
Step 5  →  K-Fold Cross-Validation     (5-fold, in-fold cleaning + SMOTE)
Step 6  →  Method Comparison Analysis
Step 7  →  ROC-AUC Evaluation
Step 8  →  Inference on Unseen Videos
```

---

## Feature Engineering

**46 hand-crafted features** across 9 categories:

| Category | Features | Purpose |
|---|---|---|
| Global Frame Difference | `mean_diff`, `max_diff`, `nonzero_ratio`, `normalized_diff` | Detect motion presence |
| Spatial Zone Differences | 8 zone-wise mean/std features | Locate WHERE motion occurs |
| Direction Asymmetry | `lr_asymmetry`, `tb_asymmetry`, `bottom_vs_top`, `bottom_minus_top` | Forward vs turning direction |
| Cross-Correlation Shift | `shift_x`, `shift_y`, `shift_magnitude` | Estimate pixel-level motion (replaces optical flow) |
| Sobel Gradient Change | `delta_gx`, `delta_gy`, `delta_gx_bottom`, `delta_gy_bottom` | Edge structure movement |
| LBP Histogram Difference | 10 histogram bins | Micro-texture change, lighting-robust |
| GLCM Texture Change | `delta_contrast`, `delta_homogeneity`, `delta_energy` | Second-order texture structure |
| HSV Value Channel | `hsv_v_top`, `hsv_v_bottom` | Illumination-independent brightness change |
| Canny Edge Change | `canny_diff` | Noise-resistant edge boundary shift |

**7 causal temporal features** added via `pandas.rolling()` (no future frames accessed):
`delta_shift_x`, `delta_shift_y`, `std_shift_x_5`, `std_shift_y_5`, `smoothness`, `flow_diff`, `flow_ratio`

After correlation-based cleaning (threshold > 0.93), **41 features** were retained for training.

---

## Models Compared

All models wrapped in `Pipeline(StandardScaler → Classifier)`.

| Model | Accuracy | Macro F1 | K-Fold Macro F1 |
|---|---|---|---|
| **Gradient Boosting** ✓ | **98.19%** | **0.9527** | **0.9400 ± 0.0152** |
| Random Forest | 97.75% | 0.9441 | 0.9363 ± 0.0156 |
| Shallow ANN (MLP) | 96.12% | 0.9137 | 0.9070 ± 0.0135 |
| SVM (RBF) | 96.43% | 0.9166 | 0.8964 ± 0.0118 |
| Logistic Regression | 90.18% | 0.8020 | 0.8045 ± 0.0132 |

**Gradient Boosting selected** for highest macro F1 and stable minority class performance across folds.

---

## Results

**Final Model: Gradient Boosting** (`n_estimators=200`, `learning_rate=0.1`, `max_depth=5`)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| AHEAD | 0.984 | 0.992 | 0.988 |
| HALTED | 0.992 | 0.991 | 0.992 |
| SHARP-LEFT | 0.921 | 0.897 | 0.906 |
| SHARP-RIGHT | 0.914 | 0.935 | 0.925 |
| **Macro Avg** | **0.953** | **0.954** | **0.953** |

- **Test Accuracy:** 98.19%
- **Macro AUC:** 0.9947
- **K-Fold Accuracy:** 97.47% ± 0.55%

<p align="center">
  <img src="results/roc_all_models.png" width="85%" alt="Per-class ROC curves for all models">
</p>

<p align="center">
  <img src="results/kfold_confusion_avg.png" width="100%" alt="Confusion matrices summed across K folds">
</p>

More plots (feature importance, correlation before/after, per-class F1) are in [`results/`](results/). The full write-up is in [`report/project-report.pdf`](report/project-report.pdf).

---

## Key Engineering Decisions

**Data Leakage Prevention**
Feature selection (correlation dropping) and SMOTE are applied strictly on training data only. A custom `FeatureCleaner` sklearn transformer fits on train, transforms both train and test — preventing test distribution from leaking into feature selection.

**Causal Temporal Features**
All rolling operations use `pandas.rolling()` which is backward-looking by default. Features are computed per-video to avoid cross-video contamination, ensuring the model can run in real-time on a live video stream.

**Class Imbalance Handling**
SMOTE oversampling applied inside each K-fold training partition only — the validation split always reflects real-world class distribution. Minority classes (SHARP-LEFT, SHARP-RIGHT) upsampled to 800 and 900 samples respectively.

---

## Project Structure

```
vehicle-motion-classification/
├── step1_extract_features.py       # Feature extraction from frame pairs
├── step2_clean_features.py         # Temporal feature engineering
├── step3_prepare_splits.py         # Train/test split, FeatureCleaner, SMOTE
├── step4_train_compare.py          # Single-split model training & comparison
├── step5_kfold_evaluation.py       # 5-fold cross-validation
├── step6_compare_methods.py        # Method comparison analysis
├── step7_roc_auc.py                # ROC-AUC evaluation
├── step8_inference.py              # Inference on unseen videos
├── plot_*.py, *.py                 # Plotting and analysis helpers
├── Processed_Video_Labels3.xlsx    # Manual frame annotations
├── requirements.txt
├── results/                        # All plots + model_comparison / kfold CSVs
└── report/project-report.pdf       # Full project report
```

---

## How to Run

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run the pipeline in order**
```bash
python step1_extract_features.py
python step2_clean_features.py
python step3_prepare_splits.py
python step4_train_compare.py
python step5_kfold_evaluation.py
python step6_compare_methods.py
python step7_roc_auc.py
python step8_inference.py
```

> Place the raw video frame folders (`0000`–`0020`) and `Processed_Video_Labels3.xlsx` in the project root before running Step 1.

---

## Technologies Used

`scikit-learn` · `OpenCV` · `scikit-image` · `scipy` · `imbalanced-learn` · `pandas` · `NumPy` · `matplotlib` · `seaborn` · `joblib`
