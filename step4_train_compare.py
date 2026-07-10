"""
step4_train_compare.py
-----------------------
Trains five conventional ML models on the balanced train set,
evaluates on the untouched test set, and saves results.

Models:
    1. Logistic Regression
    2. SVM (RBF kernel)
    3. Random Forest
    4. Gradient Boosting
    5. Shallow ANN (2 hidden layers: 128-64)

Each model is wrapped in a Pipeline(StandardScaler → classifier).

Outputs:
    model_comparison.csv      per-model accuracy, F1 per class
    confusion_matrices.png    grid of row-normalised confusion matrices
    f1_comparison.png         grouped bar chart of F1 scores
    feature_importance.png    top-20 feature importances (RF and GBM)
    best_model.pkl            best model by macro F1 (joblib format)

Usage:
    python step4_train_compare.py \
        --train train_balanced.csv \
        --test  test.csv
"""

import argparse
import time
import warnings

import joblib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

CLASS_ORDER = ["A", "H", "L", "R"]
CLASS_NAMES = {"A": "AHEAD", "H": "HALTED", "L": "SHARP-LEFT", "R": "SHARP-RIGHT"}
NON_FEATURE_COLS = ["video", "frame", "prev_frame", "label"]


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


def load_data(train_path: str, test_path: str):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    feat_cols = [c for c in train.columns if c not in NON_FEATURE_COLS]
    X_train = train[feat_cols].values
    y_train = train["label"].values
    X_test = test[feat_cols].values
    y_test = test["label"].values
    return X_train, X_test, y_train, y_test, feat_cols


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    results = []
    trained = {}

    for name, pipeline in models.items():
        print(f"  Training {name} ...", end=" ", flush=True)
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 1)

        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_per = f1_score(y_test, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)

        print(f"done in {elapsed}s  macro_F1={macro_f1:.4f}")

        results.append({
            "Model":          name,
            "Accuracy":       round(acc, 4),
            "Macro F1":       round(macro_f1, 4),
            "Weighted F1":    round(weighted_f1, 4),
            "F1 AHEAD":       round(f1_per[0], 4),
            "F1 HALTED":      round(f1_per[1], 4),
            "F1 SHARP-LEFT":  round(f1_per[2], 4),
            "F1 SHARP-RIGHT": round(f1_per[3], 4),
            "Train Time (s)": elapsed,
        })
        trained[name] = (pipeline, y_pred)

    return pd.DataFrame(results), trained


def plot_confusion_matrices(trained, y_test, output="confusion_matrices.png"):
    names = list(trained.keys())
    tick_labels = [CLASS_NAMES[c] for c in CLASS_ORDER]

    fig = plt.figure(figsize=(5 * len(names), 4.5))
    gs = gridspec.GridSpec(1, len(names), figure=fig)

    for i, name in enumerate(names):
        _, y_pred = trained[name]
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

        macro_f1 = round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4)
        acc = round(accuracy_score(y_test, y_pred), 4)

        ax = fig.add_subplot(gs[0, i])
        sns.heatmap(
            cm_norm, annot=cm, fmt="d", cmap="Blues",
            xticklabels=tick_labels, yticklabels=tick_labels,
            vmin=0, vmax=1, ax=ax, cbar=(i == len(names) - 1),
        )
        ax.set_title(f"{name}\nMacro F1={macro_f1}  Acc={acc}", fontsize=8.5, pad=5)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual" if i == 0 else "", fontsize=8)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.tick_params(axis="y", rotation=0, labelsize=7)

    fig.suptitle("Confusion Matrices — row-normalised (colour) with raw counts (text)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def plot_f1_comparison(df, output="f1_comparison.png"):
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.15
    cols = ["F1 AHEAD", "F1 HALTED", "F1 SHARP-LEFT", "F1 SHARP-RIGHT", "Macro F1"]
    colors = ["#2176ae", "#1d9e75", "#b66d0d", "#888780", "#00b4d8"]

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (col, color) in enumerate(zip(cols, colors)):
        vals = df[col].tolist()
        bars = ax.bar(x + i * width, vals, width, label=col, color=color)
        if col == "Macro F1":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.003,
                        f"macro={v}", ha="center", va="bottom", fontsize=7.5)

    ax.set_title("F1 Score Comparison Across Models and Classes", fontsize=12)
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


def plot_feature_importance(trained, feat_cols, output="feature_importance.png"):
    tree_models = {
        k: v for k, v in trained.items()
        if k in ("Random Forest", "Gradient Boosting")
    }
    if not tree_models:
        return

    fig, axes = plt.subplots(1, len(tree_models), figsize=(8 * len(tree_models), 6))
    if len(tree_models) == 1:
        axes = [axes]

    for ax, (name, (pipeline, _)) in zip(axes, tree_models.items()):
        clf = pipeline.named_steps["clf"]
        importances = clf.feature_importances_
        top_idx = np.argsort(importances)[-20:]
        ax.barh([feat_cols[i] for i in top_idx], importances[top_idx], color="#2176ae")
        ax.set_title(f"{name} — Top 20 Features", fontsize=10)
        ax.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def main(train_path: str, test_path: str):
    print("\nLoading data...")
    X_train, X_test, y_train, y_test, feat_cols = load_data(train_path, test_path)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    models = get_models()
    print("\nTraining models...")
    df_results, trained = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    df_results.to_csv("model_comparison.csv", index=False)
    print("\n" + "=" * 70)
    print(df_results[["Model", "Accuracy", "Macro F1", "F1 SHARP-LEFT",
                       "F1 SHARP-RIGHT"]].to_string(index=False))
    print("=" * 70)

    best_name = df_results.loc[df_results["Macro F1"].idxmax(), "Model"]
    best_pipeline, _ = trained[best_name]
    joblib.dump(best_pipeline, "best_model.pkl")
    print(f"\nBest model: {best_name} — saved as best_model.pkl")

    print("\nGenerating plots...")
    plot_confusion_matrices(trained, y_test)
    plot_f1_comparison(df_results)
    plot_feature_importance(trained, feat_cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train_balanced.csv")
    parser.add_argument("--test",  default="test.csv")
    args = parser.parse_args()
    main(args.train, args.test)
