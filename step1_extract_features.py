"""
step1_extract_features.py
--------------------------
Extracts hand-crafted features from consecutive frame pairs.

Allowed tools: NumPy, basic OpenCV (resize, grayscale, Sobel, absdiff,
Canny, basic morphology), skimage (LBP, GLCM), scipy (cross-correlation).
NOT used: cv2.calcOpticalFlowFarneback or any dense/sparse optical flow API.

Motion estimation uses 2D normalised cross-correlation on downsampled
grayscale patches — a classical signal-processing approach.

Feature groups (39 features per frame pair):
  1.  Global frame difference      (4)
  2.  Spatial zone differences     (8)  top / bottom / left / right means + stds
  3.  Direction asymmetry ratios   (4)
  4.  Cross-correlation shift      (3)  shift_x, shift_y, shift_magnitude
  5.  Sobel gradient change        (4)  global + bottom-region
  6.  LBP histogram difference    (10)
  7.  GLCM texture change          (3)  contrast, homogeneity, energy
  8.  HSV-V channel difference     (2)  top / bottom
  9.  Canny edge change            (1)

Usage:
    python step1_extract_features.py \
        --frames_dir ./data \
        --labels_xlsx ./Processed_Video_Labels3.xlsx \
        --output features_raw.csv
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import correlate2d
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from tqdm import tqdm

warnings.filterwarnings("ignore")

TARGET_SIZE = (320, 240)
LBP_P = 8
LBP_R = 1


def _cross_corr_shift(prev_gray: np.ndarray, curr_gray: np.ndarray):
    p = cv2.resize(prev_gray, (64, 48)).astype(np.float32)
    c = cv2.resize(curr_gray, (64, 48)).astype(np.float32)

    p -= p.mean()
    c -= c.mean()
    denom = (np.std(p) * np.std(c) + 1e-6) * p.size

    corr = correlate2d(p / denom, c, mode="same")
    py, px = np.unravel_index(np.argmax(corr), corr.shape)

    shift_x = float(px - 32)
    shift_y = float(py - 24)
    shift_magnitude = float(np.sqrt(shift_x ** 2 + shift_y ** 2))
    return shift_x, shift_y, shift_magnitude


def _glcm_props(gray: np.ndarray):
    q = (gray // 4).astype(np.uint8)
    mat = graycomatrix(q, distances=[1], angles=[0, np.pi / 2],
                       levels=64, symmetric=True, normed=True)
    contrast = graycoprops(mat, "contrast").mean()
    homogeneity = graycoprops(mat, "homogeneity").mean()
    energy = graycoprops(mat, "energy").mean()
    return float(contrast), float(homogeneity), float(energy)


def extract_features(prev_path: str, curr_path: str) -> dict | None:
    prev_bgr = cv2.imread(str(prev_path))
    curr_bgr = cv2.imread(str(curr_path))

    if prev_bgr is None or curr_bgr is None:
        return None

    prev_bgr = cv2.resize(prev_bgr, TARGET_SIZE)
    curr_bgr = cv2.resize(curr_bgr, TARGET_SIZE)
    h, w = TARGET_SIZE[1], TARGET_SIZE[0]

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    f = {}

    diff = cv2.absdiff(curr_gray, prev_gray).astype(np.float32)
    f["mean_diff"] = float(np.mean(diff))
    f["max_diff"] = float(np.max(diff))
    f["nonzero_ratio"] = float(np.count_nonzero(diff) / diff.size)
    f["normalized_diff"] = float(np.mean(diff) / (np.std(diff) + 1e-6))

    zones = {
        "top":    diff[: h // 3, :],
        "bottom": diff[2 * h // 3 :, :],
        "left":   diff[:, : w // 3],
        "right":  diff[:, 2 * w // 3 :],
    }
    for name, region in zones.items():
        f[f"{name}_mean"] = float(np.mean(region))
        f[f"{name}_std"] = float(np.std(region))

    eps = 1e-6
    f["bottom_vs_top"] = f["bottom_mean"] / (f["top_mean"] + eps)
    f["bottom_minus_top"] = f["bottom_mean"] - f["top_mean"]
    f["lr_asymmetry"] = (f["left_mean"] - f["right_mean"]) / (f["left_mean"] + f["right_mean"] + eps)
    f["tb_asymmetry"] = (f["top_mean"] - f["bottom_mean"]) / (f["top_mean"] + f["bottom_mean"] + eps)

    sx, sy, sm = _cross_corr_shift(prev_gray, curr_gray)
    f["shift_x"] = sx
    f["shift_y"] = sy
    f["shift_magnitude"] = sm
    f["motion_angle"] = float(np.arctan2(sy, sx)) if sm >= 0.5 else 0.0

    gx_p = cv2.Sobel(prev_gray, cv2.CV_64F, 1, 0)
    gy_p = cv2.Sobel(prev_gray, cv2.CV_64F, 0, 1)
    gx_c = cv2.Sobel(curr_gray, cv2.CV_64F, 1, 0)
    gy_c = cv2.Sobel(curr_gray, cv2.CV_64F, 0, 1)

    f["delta_gx"] = float(np.mean(np.abs(gx_c - gx_p)))
    f["delta_gy"] = float(np.mean(np.abs(gy_c - gy_p)))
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
    f["delta_contrast"] = cc - cp
    f["delta_homogeneity"] = hc2 - hp2
    f["delta_energy"] = ec - ep

    prev_hsv = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2HSV)
    curr_hsv = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)
    dv = cv2.absdiff(curr_hsv[:, :, 2], prev_hsv[:, :, 2]).astype(np.float32)
    f["hsv_v_top"] = float(np.mean(dv[: h // 3, :]))
    f["hsv_v_bottom"] = float(np.mean(dv[2 * h // 3 :, :]))

    ep_c = cv2.Canny(prev_gray, 50, 150)
    ec_c = cv2.Canny(curr_gray, 50, 150)
    f["canny_diff"] = float(np.mean(cv2.absdiff(ec_c, ep_c)))

    return f


def _process_pair(args):
    prev_p, curr_p, video_name, vlabels = args
    try:
        frame_key = str(int(curr_p.stem))
    except ValueError:
        frame_key = curr_p.stem

    label = vlabels.get(frame_key)
    if label is None:
        return None, f"No label for frame {curr_p.name}"

    feats = extract_features(prev_p, curr_p)
    if feats is None:
        return None, f"Read error: {curr_p.name}"

    feats.update({
        "video": video_name,
        "frame": curr_p.name,
        "prev_frame": prev_p.name,
        "label": label,
    })
    return feats, None


def load_labels(excel_path: str) -> dict:
    xl = pd.ExcelFile(excel_path)
    label_dict = {}
    for sheet in xl.sheet_names:
        df = xl.parse(sheet, header=0)
        df.columns = ["frame", "label"] + list(df.columns[2:])
        df["frame"] = df["frame"].astype(str).str.strip()
        df["label"] = df["label"].astype(str).str.strip().str.upper()
        label_dict[sheet] = dict(zip(df["frame"], df["label"]))
        print(f"  Sheet {sheet}: {len(df)} frames, classes={sorted(df['label'].unique())}")
    return label_dict


def build_dataset(frames_dir: str, labels_xlsx: str,
                  output: str, max_workers: int = 6):
    parent = Path(frames_dir)
    label_dict = load_labels(labels_xlsx)

    video_folders = sorted([p for p in parent.iterdir() if p.is_dir()])
    print(f"\nFound {len(video_folders)} video folders")

    tasks = []
    for vf in video_folders:
        name = str(int(vf.name))
        if name not in label_dict:
            print(f"  Skipping {vf.name}: no label sheet")
            continue
        vlabels = label_dict[name]
        frames = sorted(
            list(vf.glob("*.png")) + list(vf.glob("*.jpg")),
            key=lambda p: int(p.stem),
        )
        if len(frames) < 2:
            continue
        for i in range(1, len(frames)):
            tasks.append((frames[i - 1], frames[i], name, vlabels))

    print(f"Dispatching {len(tasks)} frame pairs across {max_workers} workers...\n")

    rows, skipped = [], 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_pair, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures)):
            result, err = future.result()
            if err:
                skipped += 1
            else:
                rows.append(result)

    print(f"\nDone: {len(rows)} samples, {skipped} skipped")
    df = pd.DataFrame(rows)

    meta_cols = ["video", "frame", "prev_frame", "label"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    df = df[meta_cols + feat_cols]

    df.to_csv(output, index=False)
    print(f"\nLabel distribution:\n{df['label'].value_counts().sort_index()}")
    print(f"\nSaved: {output}  shape={df.shape}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_dir",   required=True,
                        help="Root directory containing video sub-folders")
    parser.add_argument("--labels_xlsx",  required=True,
                        help="Excel file with per-video frame labels")
    parser.add_argument("--output",       default="features_raw.csv")
    parser.add_argument("--workers",      type=int, default=6)
    args = parser.parse_args()

    build_dataset(args.frames_dir, args.labels_xlsx, args.output, args.workers)
