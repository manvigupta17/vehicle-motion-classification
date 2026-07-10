"""
step8_inference.py
-------------------
Runs the trained model on an unseen test video folder and produces
per-frame and segment-wise predictions.

Causal features only: for each frame t, only frame t-1 is used.
No future frames are accessed. The first frame of each video is skipped
(no previous frame available).

Temporal features are recomputed using a rolling window of the
frames seen so far within the video — fully causal.

FEATURE PIPELINE:
    The feature_pipeline.pkl saved by step3 (FeatureCleaner) is loaded
    and applied to every frame's raw feature vector before it is passed
    to the classifier.  This guarantees that exactly the same column-drop
    list and motion_angle stabilisation that was fitted on training data
    is applied at inference — no manual hard-coding of column names needed.

Outputs (per video):
    predictions_<video_id>.csv   image_no, predicted_state
    segments_<video_id>.csv      from_image_no, to_image_no, vehicle_state

Usage:
    python step8_inference.py \
        --model            best_model.pkl \
        --feature_pipeline feature_pipeline.pkl \
        --video_dir        ./new_test_videos/0021 \
        --output_dir       ./predictions
"""

import argparse
import warnings
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.signal import correlate2d
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

warnings.filterwarnings("ignore")

TARGET_SIZE = (320, 240)
LBP_P = 8
LBP_R = 1

STATE_MAP = {"A": "AHEAD", "H": "HALTED", "L": "SHARP-LEFT", "R": "SHARP-RIGHT"}


# ── Feature extraction (identical to step1 / step2 logic) ────────────────────

def _cross_corr_shift(prev_gray, curr_gray):
    p = cv2.resize(prev_gray, (64, 48)).astype(np.float32)
    c = cv2.resize(curr_gray, (64, 48)).astype(np.float32)
    p -= p.mean()
    c -= c.mean()
    denom = (np.std(p) * np.std(c) + 1e-6) * p.size
    corr = correlate2d(p / denom, c, mode="same")
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    sx = float(px - 32)
    sy = float(py - 24)
    sm = float(np.sqrt(sx ** 2 + sy ** 2))
    return sx, sy, sm


def _glcm_props(gray):
    q = (gray // 4).astype(np.uint8)
    mat = graycomatrix(q, distances=[1], angles=[0, np.pi / 2],
                       levels=64, symmetric=True, normed=True)
    return (
        float(graycoprops(mat, "contrast").mean()),
        float(graycoprops(mat, "homogeneity").mean()),
        float(graycoprops(mat, "energy").mean()),
    )


def extract_features(prev_bgr, curr_bgr) -> dict:
    """Returns raw feature dict matching the column order of features_clean.csv
    (i.e. BEFORE the FeatureCleaner is applied)."""
    prev_bgr = cv2.resize(prev_bgr, TARGET_SIZE)
    curr_bgr = cv2.resize(curr_bgr, TARGET_SIZE)
    h, w = TARGET_SIZE[1], TARGET_SIZE[0]

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    f = {}

    diff = cv2.absdiff(curr_gray, prev_gray).astype(np.float32)
    f["mean_diff"]       = float(np.mean(diff))
    f["max_diff"]        = float(np.max(diff))
    f["nonzero_ratio"]   = float(np.count_nonzero(diff) / diff.size)
    f["normalized_diff"] = float(np.mean(diff) / (np.std(diff) + 1e-6))

    zones = {
        "top":    diff[: h // 3, :],
        "bottom": diff[2 * h // 3 :, :],
        "left":   diff[:, : w // 3],
        "right":  diff[:, 2 * w // 3 :],
    }
    for name, region in zones.items():
        f[f"{name}_mean"] = float(np.mean(region))
        f[f"{name}_std"]  = float(np.std(region))

    eps = 1e-6
    f["bottom_vs_top"]    = f["bottom_mean"] / (f["top_mean"] + eps)
    f["bottom_minus_top"] = f["bottom_mean"] - f["top_mean"]
    f["lr_asymmetry"]     = (f["left_mean"] - f["right_mean"]) / (f["left_mean"] + f["right_mean"] + eps)
    f["tb_asymmetry"]     = (f["top_mean"] - f["bottom_mean"]) / (f["top_mean"] + f["bottom_mean"] + eps)

    sx, sy, sm = _cross_corr_shift(prev_gray, curr_gray)
    f["shift_x"]         = sx
    f["shift_y"]         = sy
    f["shift_magnitude"] = sm
    f["motion_angle"]    = float(np.arctan2(sy, sx)) if sm >= 0.5 else 0.0

    gx_p = cv2.Sobel(prev_gray, cv2.CV_64F, 1, 0)
    gy_p = cv2.Sobel(prev_gray, cv2.CV_64F, 0, 1)
    gx_c = cv2.Sobel(curr_gray, cv2.CV_64F, 1, 0)
    gy_c = cv2.Sobel(curr_gray, cv2.CV_64F, 0, 1)
    f["delta_gx"]        = float(np.mean(np.abs(gx_c - gx_p)))
    f["delta_gy"]        = float(np.mean(np.abs(gy_c - gy_p)))
    f["delta_gx_bottom"] = float(np.mean(np.abs((gx_c - gx_p)[2 * h // 3 :, :])))
    f["delta_gy_bottom"] = float(np.mean(np.abs((gy_c - gy_p)[2 * h // 3 :, :])))

    lbp_p = local_binary_pattern(prev_gray, LBP_P, LBP_R, method="uniform")
    lbp_c = local_binary_pattern(curr_gray, LBP_P, LBP_R, method="uniform")
    hp, _ = np.histogram(lbp_p.ravel(), bins=LBP_P + 2)
    hc, _ = np.histogram(lbp_c.ravel(), bins=LBP_P + 2)
    hp = hp / (hp.sum() + 1e-9)
    hc = hc / (hc.sum() + 1e-9)
    for i, v in enumerate(hc - hp):
        f[f"lbp_diff_{i}"] = float(v)

    cp, hp2, ep = _glcm_props(prev_gray)
    cc, hc2, ec = _glcm_props(curr_gray)
    f["delta_contrast"]    = cc - cp
    f["delta_homogeneity"] = hc2 - hp2
    f["delta_energy"]      = ec - ep

    prev_hsv = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2HSV)
    curr_hsv = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)
    dv = cv2.absdiff(curr_hsv[:, :, 2], prev_hsv[:, :, 2]).astype(np.float32)
    f["hsv_v_top"]    = float(np.mean(dv[: h // 3, :]))
    f["hsv_v_bottom"] = float(np.mean(dv[2 * h // 3 :, :]))

    ep_c = cv2.Canny(prev_gray, 50, 150)
    ec_c = cv2.Canny(curr_gray, 50, 150)
    f["canny_diff"] = float(np.mean(cv2.absdiff(ec_c, ep_c)))

    return f


def build_temporal_features(feat: dict, history: dict) -> dict:
    """Adds causal temporal features in-place using rolling history deques."""
    sx = feat["shift_x"]
    sy = feat["shift_y"]
    md = feat["mean_diff"]

    history["shift_x"].append(sx)
    history["shift_y"].append(sy)
    history["mean_diff"].append(md)

    prev_sx = list(history["shift_x"])[-2]   if len(history["shift_x"])   >= 2 else sx
    prev_sy = list(history["shift_y"])[-2]   if len(history["shift_y"])   >= 2 else sy
    prev_md = list(history["mean_diff"])[-2] if len(history["mean_diff"]) >= 2 else md

    feat["delta_shift_x"] = sx - prev_sx
    feat["delta_shift_y"] = sy - prev_sy
    feat["std_shift_x_5"] = float(np.std(list(history["shift_x"])))
    feat["std_shift_y_5"] = float(np.std(list(history["shift_y"])))
    feat["smoothness"]    = float(np.mean(list(history["mean_diff"])))
    feat["flow_diff"]     = md - prev_md
    feat["flow_ratio"]    = md / (prev_md + 1e-6)
    return feat


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_video(model, feature_pipeline, video_dir: str, output_dir: str):
    """
    Parameters
    ----------
    model : fitted sklearn Pipeline (StandardScaler → classifier)
    feature_pipeline : fitted Pipeline containing FeatureCleaner from step3.
        Applied to every frame's raw feature vector before the model sees it.
    """
    video_path = Path(video_dir)
    video_id   = video_path.name
    out_path   = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frames = sorted(
        list(video_path.glob("*.png")) + list(video_path.glob("*.jpg")),
        key=lambda p: int(p.stem),
    )

    if len(frames) < 2:
        print(f"  [SKIP] {video_id}: fewer than 2 frames")
        return

    print(f"Processing video {video_id}: {len(frames)} frames")

    # Columns produced by step2 (features_clean.csv), before cleaning.
    # The FeatureCleaner inside feature_pipeline knows which subset to keep.
    cleaner     = feature_pipeline.named_steps["cleaner"]
    raw_cols    = cleaner.feature_names          # full pre-cleaning column list
    clean_cols  = cleaner.get_feature_names_out() # post-cleaning column list

    # Sanity-check: model must expect the cleaned column set
    if hasattr(model, "feature_names_in_"):
        assert list(model.feature_names_in_) == clean_cols, (
            "Model feature names do not match feature_pipeline output columns. "
            "Ensure best_model.pkl and feature_pipeline.pkl are from the same run."
        )

    history = {
        "shift_x":   deque(maxlen=5),
        "shift_y":   deque(maxlen=5),
        "mean_diff": deque(maxlen=5),
    }

    rows     = []
    prev_bgr = cv2.imread(str(frames[0]))

    for frame_path in frames[1:]:
        curr_bgr = cv2.imread(str(frame_path))
        if curr_bgr is None or prev_bgr is None:
            prev_bgr = curr_bgr
            continue

        # ── 1. Extract raw + temporal features ───────────────────────────────
        feat = extract_features(prev_bgr, curr_bgr)
        feat = build_temporal_features(feat, history)

        # ── 2. Assemble raw feature vector in training column order ───────────
        x_raw = np.array([[feat.get(c, 0.0) for c in raw_cols]])

        # ── 3. Apply the train-fitted feature pipeline (column drop + angle) ──
        x_clean = feature_pipeline.transform(x_raw)

        # ── 4. Classify ───────────────────────────────────────────────────────
        label = model.predict(x_clean)[0]
        state = STATE_MAP.get(label, label)

        rows.append({
            "image_no":        int(frame_path.stem),
            "predicted_state": state,
        })
        prev_bgr = curr_bgr

    # ── Save per-frame predictions ────────────────────────────────────────────
    df_frames = pd.DataFrame(rows)
    frame_csv = out_path / f"predictions_{video_id}.csv"
    df_frames.to_csv(frame_csv, index=False)
    print(f"  Saved: {frame_csv}")

    # ── Build and save segment-level summary ──────────────────────────────────
    segments = []
    if not df_frames.empty:
        current_state = df_frames.iloc[0]["predicted_state"]
        seg_start     = df_frames.iloc[0]["image_no"]
        for _, row in df_frames.iloc[1:].iterrows():
            if row["predicted_state"] != current_state:
                segments.append({
                    "from_image_no": seg_start,
                    "to_image_no":   row["image_no"] - 1,
                    "vehicle_state": current_state,
                })
                current_state = row["predicted_state"]
                seg_start     = row["image_no"]
        segments.append({
            "from_image_no": seg_start,
            "to_image_no":   df_frames.iloc[-1]["image_no"],
            "vehicle_state": current_state,
        })

    df_segs = pd.DataFrame(segments)
    seg_csv = out_path / f"segments_{video_id}.csv"
    df_segs.to_csv(seg_csv, index=False)
    print(f"  Saved: {seg_csv}")
    print(f"\nSegments:\n{df_segs.to_string(index=False)}\n")
    return df_frames, df_segs


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",            default="best_model.pkl")
    parser.add_argument("--feature_pipeline", default="feature_pipeline.pkl",
                        help="Fitted FeatureCleaner pipeline saved by step3")
    parser.add_argument("--video_dir",  required=True,
                        help="Path to folder containing frames for ONE video")
    parser.add_argument("--output_dir", default="./predictions")
    args = parser.parse_args()

    model            = joblib.load(args.model)
    feature_pipeline = joblib.load(args.feature_pipeline)
    predict_video(model, feature_pipeline, args.video_dir, args.output_dir)
