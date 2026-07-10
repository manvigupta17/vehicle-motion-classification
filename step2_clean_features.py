"""
step2_clean_features.py
-----------------------
Sorts frames and engineers causal temporal features.

"Causal" means: for frame t, only frames t-1, t-2, ... are used.
No future frames are accessed. This mirrors real inference conditions.

NOTE ON DESIGN:
    Feature extraction (step1) and temporal engineering (this step) are
    legitimately performed on the full dataset before the train/test split,
    because they do not make any statistical decisions that could leak
    information from test rows into training decisions.

    Any data-driven CLEANING decisions — i.e. decisions whose parameters
    are estimated from the data (e.g. which columns are redundant based on
    correlation, or threshold values derived from the distribution) — are
    intentionally deferred to step3, where they are fitted on training data
    only and then applied to both train and test sets via a sklearn Pipeline.

Operations in this step (all data-independent or purely causal):
  1. Sort by video then frame number (required for correct temporal order)
  2. Add causal temporal features:
       delta_shift_x / delta_shift_y  — frame-to-frame change in shift
       std_shift_x_5 / std_shift_y_5  — rolling 5-frame std (past window)
       smoothness                      — rolling 5-frame mean of mean_diff
       flow_diff / flow_ratio          — rolling difference and ratio of mean_diff

Operations moved to step3 (must be fitted on train only):
  - Dropping columns that are correlated > 0.93 with retained features
    (the correlation is computed on training rows; the drop list is then
     applied identically to the test set)
  - Stabilising motion_angle at near-zero motion
    (the 0.5 threshold is a fixed design choice, but applying it here is
     fine in principle; it is moved to step3 for consistency so all
     feature transformations live in one place)

Usage:
    python step2_clean_features.py \
        --input features_raw.csv \
        --output features_clean.csv
"""

import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def engineer_temporal(input_path: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    print(f"Loaded: {df.shape}")

    # ── 1. Sort by video then integer frame number ──────────────────────────
    df["_frame_int"] = df["frame"].apply(
        lambda x: int(str(x).replace(".png", "").replace(".jpg", ""))
    )
    df = df.sort_values(["video", "_frame_int"]).reset_index(drop=True)
    df.drop(columns=["_frame_int"], inplace=True)

    # ── 2. Causal temporal features ─────────────────────────────────────────
    # All computed per-video using only past frames (pandas rolling is causal
    # by default: each position uses rows up to and including itself).
    grp = df.groupby("video")

    df["delta_shift_x"] = grp["shift_x"].diff().fillna(0.0)
    df["delta_shift_y"] = grp["shift_y"].diff().fillna(0.0)

    df["std_shift_x_5"] = grp["shift_x"].transform(
        lambda s: s.rolling(5, min_periods=1).std().fillna(0.0)
    )
    df["std_shift_y_5"] = grp["shift_y"].transform(
        lambda s: s.rolling(5, min_periods=1).std().fillna(0.0)
    )

    df["smoothness"] = grp["mean_diff"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )

    df["flow_diff"] = grp["mean_diff"].transform(
        lambda s: s.diff().fillna(0.0)
    )
    df["flow_ratio"] = grp["mean_diff"].transform(
        lambda s: s / (s.shift(1).fillna(s.iloc[0]) + 1e-6)
    )

    # ── 3. Null check ────────────────────────────────────────────────────────
    null_counts = df.isnull().sum()
    if null_counts.any():
        print("Null values found — filling with 0:")
        print(null_counts[null_counts > 0])
        df.fillna(0.0, inplace=True)

    df.to_csv(output_path, index=False)
    print(f"\nLabel distribution:\n{df['label'].value_counts().sort_index()}")
    print(f"\nFinal shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"\nSaved: {output_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="features_raw.csv")
    parser.add_argument("--output", default="features_clean.csv")
    args = parser.parse_args()

    engineer_temporal(args.input, args.output)
