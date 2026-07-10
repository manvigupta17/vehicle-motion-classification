"""
step5_kfold_evaluation.py
--------------------------
Stratified K-Fold cross-validation with feature cleaning AND SMOTE both
applied inside each fold, fitted on the train portion only.

WHY CLEANING MUST GO INSIDE THE FOLD:
    Correlation-based column dropping is a statistical decision whose
    parameters are estimated from data.  If it were applied to the full
    dataset before folding, the validation rows would have influenced which
    columns are kept — a form of data leakage.  Fitting the FeatureCleaner
    only on the train portion of each fold and then transforming the
    validation fold with those same fitted parameters prevents this and
    produces honest, generalisable performance estimates.

WHY SMOTE MUST GO INSIDE THE FOLD:
    Applying SMOTE before creating folds allows synthetic samples generated
    from a minority original to appear in both train and validation partitions.
    The model has effectively seen the validation data — data leakage.
    Applying SMOTE only to the train portion of each fold prevents this.

Pipeline per fold:
    Full data
      └─► StratifiedKFold → train_fold + val_fold
               train_fold ──► FeatureCleaner.fit_transform ──► clean_train
               val_fold   ──► FeatureCleaner.transform     ──► clean_val
               clean_train ──► SMOTE ──► balanced_train
               balanced_train ──► fit model
               clean_val (untouched labels, no SMOTE) ──► evaluate

Outputs:
    kfold_results.csv        per-fold metrics for every model
    kfold_summary.csv        mean ± std across folds
    kfold_f1_comparison.png  grouped bar chart with error bars
    kfold_confusion_avg.png  confusion matrices summed over all folds

Usage:
    python step5_kfold_evaluation.py \
        --csv features_clean.csv \
        --k   5
"""

import argparse
import warnings
from collections import Counter

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

CLASS_ORDER = ["A", "H", "L", "R"]
CLASS_NAMES = {"A": "AHEAD", "H": "HALTED", "L": "SHARP-LEFT", "R": "SHARP-RIGHT"}
NON_FEAT = ["video", "frame", "prev_frame", "label"]
CORR_THRESHOLD = 0.93
MOTION_ANGLE_MIN_MAGNITUDE = 0.5


# ── FeatureCleaner (identical to step3) ──────────────────────────────────────

class FeatureCleaner(BaseEstimator, TransformerMixin):
    """
    Fits on a training array and column-name list; applies the same
    cleaning to any array:

      1. Drops columns whose absolute Pearson correlation with an already-
         retained column exceeds `corr_threshold` (greedy left-to-right,
         decided from training rows only).
      2. Zeros out motion_angle wherever shift_magnitude < motion_angle_min_mag.
    """

    def __init__(self, feature_names: list,
                 corr_threshold: float = CORR_THRESHOLD,
                 motion_angle_min_mag: float = MOTION_ANGLE_MIN_MAGNITUDE):
        self.feature_names = feature_names
        self.corr_threshold = corr_threshold
        self.motion_angle_min_mag = motion_angle_min_mag

    def fit(self, X: np.ndarray, y=None):
        df = pd.DataFrame(X, columns=self.feature_names)
        corr = df.corr().abs()
        keep, dropped = [], []
        for col in df.columns:
            if col in dropped:
                continue
            if keep and any(corr.loc[col, k] > self.corr_threshold
                            for k in keep if k in corr.columns):
                dropped.append(col)
                continue
            keep.append(col)

        self.cols_to_drop_ = [c for c in dropped if c in self.feature_names]
        self.cols_to_keep_ = [c for c in self.feature_names
                               if c not in self.cols_to_drop_]
        self.keep_idx_ = [self.feature_names.index(c) for c in self.cols_to_keep_]

        self._mag_keep_idx = (self.cols_to_keep_.index("shift_magnitude")
                               if "shift_magnitude" in self.cols_to_keep_ else None)
        self._ang_keep_idx = (self.cols_to_keep_.index("motion_angle")
                               if "motion_angle" in self.cols_to_keep_ else None)
        return self

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        X_out = X[:, self.keep_idx_].copy()
        if self._mag_keep_idx is not None and self._ang_keep_idx is not None:
            low_motion = X_out[:, self._mag_keep_idx] < self.motion_angle_min_mag
            X_out[low_motion, self._ang_keep_idx] = 0.0
        return X_out

    def get_feature_names_out(self) -> list:
        return self.cols_to_keep_


# ── Model definitions ─────────────────────────────────────────────────────────

def get_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000, C=1.0,
                multi_class="multinomial", solver="lbfgs", random_state=42,
            )),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                class_weight="balanced", kernel="rbf", C=10,
                gamma="scale", probability=True, random_state=42,
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                class_weight="balanced", n_estimators=300,
                max_depth=None, min_samples_leaf=2,
                n_jobs=-1, random_state=42,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1,
                max_depth=5, subsample=0.8, random_state=42,
            )),
        ]),
        "Shallow ANN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64), activation="relu",
                solver="adam", alpha=0.001, learning_rate="adaptive",
                max_iter=500, random_state=42,
            )),
        ]),
    }


# ── SMOTE helper (applied after cleaning) ─────────────────────────────────────

def smote_fold(X_train_fold: np.ndarray, y_train_fold: np.ndarray):
    counts = Counter(y_train_fold)
    target_L = max(counts.get("L", 0), min(counts.get("H", 0), 800))
    target_R = max(counts.get("R", 0), min(counts.get("H", 0), 900))
    strategy = {
        "A": counts["A"],
        "H": counts["H"],
        "L": target_L,
        "R": target_R,
    }
    k = min(5, min(counts.values()) - 1)
    smote = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=42)
    return smote.fit_resample(X_train_fold, y_train_fold)


# ── K-Fold loop ───────────────────────────────────────────────────────────────

def run_kfold(X: np.ndarray, y: np.ndarray, feat_cols: list,
              model_name: str, pipeline, n_splits: int = 5):
    """
    Parameters
    ----------
    X : raw feature matrix from features_clean.csv (before cleaning).
    feat_cols : column names corresponding to X columns.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_metrics = []
    cm_accum = np.zeros((len(CLASS_ORDER), len(CLASS_ORDER)), dtype=int)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr_raw, X_val_raw = X[train_idx], X[val_idx]
        y_tr,     y_val     = y[train_idx], y[val_idx]

        # ── Step A: fit cleaner on this fold's train rows only ────────────────
        cleaner = FeatureCleaner(feature_names=feat_cols)
        X_tr_clean  = cleaner.fit_transform(X_tr_raw, y_tr)
        X_val_clean = cleaner.transform(X_val_raw)          # apply, don't refit

        # ── Step B: SMOTE on cleaned train only ───────────────────────────────
        X_tr_bal, y_tr_bal = smote_fold(X_tr_clean, y_tr)

        # ── Step C: fit model, evaluate on clean (not SMOTEd) val set ─────────
        pipeline.fit(X_tr_bal, y_tr_bal)
        y_pred = pipeline.predict(X_val_clean)

        f1_per = f1_score(y_val, y_pred, labels=CLASS_ORDER,
                          average=None, zero_division=0)
        macro_f1    = f1_score(y_val, y_pred, average="macro",     zero_division=0)
        weighted_f1 = f1_score(y_val, y_pred, average="weighted",  zero_division=0)
        acc         = accuracy_score(y_val, y_pred)

        fold_metrics.append({
            "model":          model_name,
            "fold":           fold_idx,
            "accuracy":       round(acc, 4),
            "macro_f1":       round(macro_f1, 4),
            "weighted_f1":    round(weighted_f1, 4),
            "f1_AHEAD":       round(f1_per[CLASS_ORDER.index("A")], 4),
            "f1_HALTED":      round(f1_per[CLASS_ORDER.index("H")], 4),
            "f1_SHARP_LEFT":  round(f1_per[CLASS_ORDER.index("L")], 4),
            "f1_SHARP_RIGHT": round(f1_per[CLASS_ORDER.index("R")], 4),
            "train_size":     len(X_tr_bal),
            "val_size":       len(X_val_clean),
        })
        cm_accum += confusion_matrix(y_val, y_pred, labels=CLASS_ORDER)

        print(f"    Fold {fold_idx}/{n_splits} — "
              f"macro_F1={macro_f1:.4f}  acc={acc:.4f}  "
              f"L={f1_per[CLASS_ORDER.index('L')]:.3f}  "
              f"R={f1_per[CLASS_ORDER.index('R')]:.3f}")

    return fold_metrics, cm_accum


# ── Summary / plotting (unchanged) ───────────────────────────────────────────

def build_summary(all_fold_metrics: list) -> pd.DataFrame:
    df = pd.DataFrame(all_fold_metrics)
    metric_cols = ["accuracy", "macro_f1", "weighted_f1",
                   "f1_AHEAD", "f1_HALTED", "f1_SHARP_LEFT", "f1_SHARP_RIGHT"]
    rows = []
    for model_name, grp in df.groupby("model"):
        row = {"model": model_name}
        for col in metric_cols:
            row[f"{col}_mean"] = round(grp[col].mean(), 4)
            row[f"{col}_std"]  = round(grp[col].std(),  4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)


def plot_f1_comparison(summary: pd.DataFrame, output="kfold_f1_comparison.png"):
    models  = summary["model"].tolist()
    classes = ["AHEAD", "HALTED", "SHARP_LEFT", "SHARP_RIGHT", "macro"]
    labels  = ["F1 AHEAD", "F1 HALTED", "F1 SHARP-LEFT", "F1 SHARP-RIGHT", "Macro F1"]
    colors  = ["#2176ae", "#57b8ff", "#b66d0d", "#888780", "#1d9e75"]

    x     = np.arange(len(models))
    width = 0.15
    fig, ax = plt.subplots(figsize=(13, 5))

    for i, (cls, label, color) in enumerate(zip(classes, labels, colors)):
        col_m = f"f1_{cls}_mean" if cls != "macro" else "macro_f1_mean"
        col_s = f"f1_{cls}_std"  if cls != "macro" else "macro_f1_std"
        means = summary[col_m].tolist()
        stds  = summary[col_s].tolist()
        ax.bar(x + i * width, means, width, label=label, color=color,
               yerr=stds, capsize=3, error_kw={"linewidth": 0.8})

    ax.set_title("K-Fold F1 Scores — mean ± std across folds", fontsize=12)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.1)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
    ax.axhline(0.8, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def plot_confusion_matrices(cm_dict: dict, output="kfold_confusion_avg.png"):
    n = len(cm_dict)
    tick_labels = [CLASS_NAMES[c] for c in CLASS_ORDER]
    fig = plt.figure(figsize=(6 * n, 5))
    gs  = gridspec.GridSpec(1, n, figure=fig)

    for i, (name, cm) in enumerate(cm_dict.items()):
        ax      = fig.add_subplot(gs[0, i])
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        sns.heatmap(
            cm_norm, annot=cm, fmt="d", cmap="Blues",
            xticklabels=tick_labels, yticklabels=tick_labels,
            vmin=0, vmax=1, ax=ax, cbar=(i == n - 1),
        )
        ax.set_title(f"{name}\n(summed across folds)", fontsize=9, pad=6)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual" if i == 0 else "", fontsize=8)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.tick_params(axis="y", rotation=0,  labelsize=7)

    fig.suptitle(
        "Confusion matrices — summed over all K folds (colour = row-normalised recall)",
        fontsize=10, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main(csv_path: str, n_splits: int):
    df = pd.read_csv(csv_path)
    feat_cols = [c for c in df.columns if c not in NON_FEAT]
    X = df[feat_cols].values
    y = df["label"].values

    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Labels: {dict(Counter(y))}\n")

    models = get_models()
    all_fold_metrics = []
    cm_dict = {}

    for model_name, pipeline in models.items():
        print(f"{'─' * 55}")
        print(f"  Model: {model_name}")
        fold_metrics, cm_accum = run_kfold(
            X, y, feat_cols, model_name, pipeline, n_splits
        )
        all_fold_metrics.extend(fold_metrics)
        cm_dict[model_name] = cm_accum

    df_folds = pd.DataFrame(all_fold_metrics)
    df_folds.to_csv("kfold_results.csv", index=False)

    summary = build_summary(all_fold_metrics)
    summary.to_csv("kfold_summary.csv", index=False)

    print("\n" + "=" * 80)
    print("K-FOLD SUMMARY (mean ± std)")
    print("=" * 80)
    cols = ["model", "accuracy_mean", "macro_f1_mean", "macro_f1_std",
            "f1_AHEAD_mean", "f1_HALTED_mean",
            "f1_SHARP_LEFT_mean", "f1_SHARP_RIGHT_mean"]
    print(summary[cols].to_string(index=False))
    best = summary.iloc[0]
    print(f"\nBest model: {best['model']}  "
          f"macro_F1 = {best['macro_f1_mean']} ± {best['macro_f1_std']}")
    print("=" * 80)

    print("\nGenerating plots...")
    plot_f1_comparison(summary)
    plot_confusion_matrices(cm_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="features_clean.csv")
    parser.add_argument("--k",   type=int, default=5)
    args = parser.parse_args()
    main(args.csv, args.k)
