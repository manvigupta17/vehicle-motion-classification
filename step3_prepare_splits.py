"""
step3_prepare_splits.py
-----------------------
Stratified train/test split, data-driven feature cleaning fitted on
training data only, followed by SMOTE on the training set only.

WHY CLEANING MUST BE FITTED ON TRAIN ONLY:
    step2 adds temporal features but makes no statistical decisions about
    which columns to keep or how to transform values.  Those decisions are
    made here, after the split, so test data has zero influence on them:

    1. Redundant-column removal — correlation is computed on X_train only.
       The resulting drop list is then applied identically to X_test.

    2. motion_angle stabilisation — the 0.5 threshold is a fixed design
       constant, but it is applied here (inside the pipeline) so that all
       feature transformations are consistently train-fitted and test-applied
       in one place.

    Both transformations are wrapped in a sklearn-compatible
    ColumnCleaner transformer and composed into a Pipeline that is saved
    as feature_pipeline.pkl.  Downstream steps (4, 5, 7, 8) load this
    pipeline to apply the identical transformation to any new data.

WHY SMOTE STAYS HERE (train only):
    The test set must reflect the real-world class distribution.  SMOTE
    applied before splitting causes synthetic minority samples to appear in
    both partitions — data leakage that inflates minority-class metrics.

WHY STRATIFIED SPLIT:
    Minority classes (L: ~332, R: ~461) must appear in both train and test.
    Without stratification a random split can concentrate them in one
    partition.

Target after SMOTE:
    L → 800  (from ~265 train samples)
    R → 900  (from ~369 train samples)
    H → unchanged (~941)
    A → unchanged (~4747)

Outputs:
    feature_pipeline.pkl  fitted cleaning transformer (no scaler — that
                          lives inside each model pipeline in step4/5/7)
    train_balanced.csv    balanced training set (after cleaning + SMOTE)
    test.csv              untouched test set (after cleaning, no SMOTE)

Usage:
    python step3_prepare_splits.py \
        --input features_clean.csv \
        --output_dir . \
        --test_size 0.2
"""

import argparse
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

NON_FEATURE_COLS = ["video", "frame", "prev_frame", "label"]
CORR_THRESHOLD = 0.93
MOTION_ANGLE_MIN_MAGNITUDE = 0.5   # fixed design constant


# ── Custom transformer ────────────────────────────────────────────────────────

class FeatureCleaner(BaseEstimator, TransformerMixin):
    """
    Fits on training feature-matrix (numpy array) together with column names,
    then applies the same cleaning to any array:

      1. Drops columns whose absolute Pearson correlation with an already-
         retained column exceeds `corr_threshold` (greedy left-to-right).
      2. Zeros out motion_angle wherever shift_magnitude < motion_angle_min_mag.

    Parameters
    ----------
    feature_names : list[str]
        Column names corresponding to the input array columns.
    corr_threshold : float
        Columns correlated above this value with a retained column are dropped.
    motion_angle_min_mag : float
        motion_angle is set to 0 when shift_magnitude is below this value.
    """

    def __init__(self, feature_names: list,
                 corr_threshold: float = CORR_THRESHOLD,
                 motion_angle_min_mag: float = MOTION_ANGLE_MIN_MAGNITUDE):
        self.feature_names = feature_names
        self.corr_threshold = corr_threshold
        self.motion_angle_min_mag = motion_angle_min_mag

    # ── fit: learn drop list from training data ───────────────────────────────
    def fit(self, X: np.ndarray, y=None):
        df = pd.DataFrame(X, columns=self.feature_names)

        # Greedy correlation-based column dropping (decided on train only)
        corr = df.corr().abs()
        keep = []
        dropped = []
        for col in df.columns:
            if col in dropped:
                continue
            if keep:
                # Check correlation with all already-retained columns
                if any(corr.loc[col, k] > self.corr_threshold for k in keep
                       if k in corr.columns):
                    dropped.append(col)
                    continue
            keep.append(col)

        self.cols_to_drop_ = [c for c in dropped if c in self.feature_names]
        self.cols_to_keep_ = [c for c in self.feature_names
                               if c not in self.cols_to_drop_]

        # Indices for fast numpy operations
        self.keep_idx_ = [self.feature_names.index(c) for c in self.cols_to_keep_]

        # Indices for motion_angle stabilisation (may not exist in all datasets)
        self._mag_idx = (self.feature_names.index("shift_magnitude")
                         if "shift_magnitude" in self.feature_names else None)
        self._ang_idx = (self.feature_names.index("motion_angle")
                         if "motion_angle" in self.feature_names else None)
        # After column dropping these indices shift — store post-drop positions
        self._mag_keep_idx = (self.cols_to_keep_.index("shift_magnitude")
                               if "shift_magnitude" in self.cols_to_keep_ else None)
        self._ang_keep_idx = (self.cols_to_keep_.index("motion_angle")
                               if "motion_angle" in self.cols_to_keep_ else None)

        print(f"  FeatureCleaner.fit: keeping {len(self.cols_to_keep_)} / "
              f"{len(self.feature_names)} columns "
              f"(dropped {len(self.cols_to_drop_)}: {self.cols_to_drop_})")
        return self

    # ── transform: apply learned decisions to any split ───────────────────────
    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        # 1. Apply the train-fitted drop list
        X_out = X[:, self.keep_idx_].copy()

        # 2. Stabilise motion_angle using fixed design threshold
        if self._mag_keep_idx is not None and self._ang_keep_idx is not None:
            low_motion = X_out[:, self._mag_keep_idx] < self.motion_angle_min_mag
            X_out[low_motion, self._ang_keep_idx] = 0.0

        return X_out

    def get_feature_names_out(self) -> list:
        return self.cols_to_keep_


# ── Main ──────────────────────────────────────────────────────────────────────

def prepare_splits(input_path: str, output_dir: str,
                   test_size: float = 0.2, random_state: int = 42):
    df = pd.read_csv(input_path)
    feat_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feat_cols].values
    y = df["label"].values

    print("Original label distribution:")
    print(pd.Series(y).value_counts().sort_index())

    # ── 1. Stratified split (before any data-driven cleaning) ─────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    print(f"\nAfter stratified split (test_size={test_size}):")
    print(f"  Train: {len(X_train_raw)}  |  Test: {len(X_test_raw)}")
    print("\nTrain label counts:")
    print(pd.Series(y_train).value_counts().sort_index())
    print("\nTest label counts:")
    print(pd.Series(y_test).value_counts().sort_index())

    # ── 2. Fit cleaning pipeline on TRAIN only, transform both splits ──────────
    cleaner = FeatureCleaner(feature_names=feat_cols)
    feature_pipeline = Pipeline([("cleaner", cleaner)])

    X_train_clean = feature_pipeline.fit_transform(X_train_raw, y_train)
    X_test_clean  = feature_pipeline.transform(X_test_raw)

    clean_feat_cols = cleaner.get_feature_names_out()
    print(f"\nCleaned feature count: {len(clean_feat_cols)}")

    # Save pipeline so downstream steps can apply the same transformation
    pipeline_path = f"{output_dir}/feature_pipeline.pkl"
    joblib.dump(feature_pipeline, pipeline_path)
    print(f"Saved: {pipeline_path}")

    # ── 3. SMOTE on cleaned TRAIN only ────────────────────────────────────────
    counts = Counter(y_train)
    target_L = max(counts.get("L", 0), min(counts.get("H", 0), 800))
    target_R = max(counts.get("R", 0), min(counts.get("H", 0), 900))
    sampling_strategy = {
        "A": counts["A"],
        "H": counts["H"],
        "L": target_L,
        "R": target_R,
    }
    k_neighbors = min(5, min(counts.values()) - 1)

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X_train_bal, y_train_bal = smote.fit_resample(X_train_clean, y_train)

    print(f"\nAfter SMOTE:")
    print(pd.Series(y_train_bal).value_counts().sort_index())
    print(f"Train grew from {len(X_train_clean)} → {len(X_train_bal)} rows")

    # ── 4. Save CSVs ──────────────────────────────────────────────────────────
    train_df = pd.DataFrame(X_train_bal, columns=clean_feat_cols)
    train_df["label"] = y_train_bal

    test_df = pd.DataFrame(X_test_clean, columns=clean_feat_cols)
    test_df["label"] = y_test

    train_path = f"{output_dir}/train_balanced.csv"
    test_path  = f"{output_dir}/test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,   index=False)

    print(f"\nSaved: {train_path}  shape={train_df.shape}")
    print(f"Saved: {test_path}  shape={test_df.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      default="features_clean.csv")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--test_size",  type=float, default=0.2)
    args = parser.parse_args()

    prepare_splits(args.input, args.output_dir, args.test_size)
