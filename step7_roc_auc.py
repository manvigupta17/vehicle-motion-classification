"""
step7_roc_auc.py
-----------------
Computes ROC curves and AUC scores for all five models using the
One-vs-Rest (OvR) strategy for multiclass classification.

OvR strategy: each class is treated as positive against all others
combined. This produces one ROC curve per class per model (4 × 5 = 20
curves total), which is the standard approach for multiclass ROC.

Outputs:
    roc_per_model.png      one subplot per model, 4 class curves each
    roc_all_models.png     one subplot per class, all models overlaid
    auc_summary.csv        AUC scores for every model × class

Usage:
    python step7_roc_auc.py \
        --train train_balanced.csv \
        --test  test.csv
"""

import argparse
import warnings

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

CLASS_ORDER = ["A", "H", "L", "R"]
CLASS_NAMES = {"A": "AHEAD", "H": "HALTED", "L": "SHARP-LEFT", "R": "SHARP-RIGHT"}
CLASS_COLORS = {"A": "#2176ae", "H": "#1d9e75", "L": "#b66d0d", "R": "#993556"}
MODEL_STYLES = {
    "Logistic Regression": ("--",              1.4),
    "SVM (RBF)":           (":",               2.0),
    "Random Forest":       ("-.",              1.6),
    "Gradient Boosting":   ("-",               2.2),
    "Shallow ANN":         ((0, (3, 1, 1, 1)), 1.6),
}
NON_FEAT = ["video", "frame", "prev_frame", "label"]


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
    feat_cols = [c for c in train.columns if c not in NON_FEAT]
    X_train = train[feat_cols].values
    y_train = train["label"].values
    X_test = test[feat_cols].values
    y_test = test["label"].values
    y_test_bin = label_binarize(y_test, classes=CLASS_ORDER)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test_bin


def compute_roc(models, X_train, X_test, y_train, y_test_bin):
    roc_data = {}
    for name, pipeline in models.items():
        print(f"  Fitting {name} ...", end=" ", flush=True)
        pipeline.fit(X_train, y_train)

        proba = pipeline.predict_proba(X_test)
        clf = pipeline.named_steps["clf"]
        col_idx = [list(clf.classes_).index(c) for c in CLASS_ORDER]
        proba = proba[:, col_idx]

        roc_data[name] = {}
        for i, cls in enumerate(CLASS_ORDER):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], proba[:, i])
            auc_score = auc(fpr, tpr)
            roc_data[name][cls] = (fpr, tpr, round(auc_score, 4))

        macro_auc = round(np.mean([roc_data[name][c][2] for c in CLASS_ORDER]), 4)
        roc_data[name]["macro"] = macro_auc
        print(f"macro_AUC={macro_auc}")
    return roc_data


def plot_per_model(roc_data: dict, output="roc_per_model.png"):
    n = len(roc_data)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = axes.flatten()

    for idx, (model_name, class_rocs) in enumerate(roc_data.items()):
        ax = axes[idx]
        for cls in CLASS_ORDER:
            fpr, tpr, auc_score = class_rocs[cls]
            ax.plot(fpr, tpr, color=CLASS_COLORS[cls], linewidth=1.8,
                    label=f"{CLASS_NAMES[cls]}  (AUC={auc_score})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.4)
        ax.set_title(f"{model_name}\nMacro AUC = {class_rocs['macro']}", fontsize=10)
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, alpha=0.2, linewidth=0.5)

    for i in range(idx + 1, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("ROC Curves — One-vs-Rest per class, per model",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def plot_all_models(roc_data: dict, output="roc_all_models.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax_idx, cls in enumerate(CLASS_ORDER):
        ax = axes.flatten()[ax_idx]
        for model_name, class_rocs in roc_data.items():
            fpr, tpr, auc_score = class_rocs[cls]
            ls, lw = MODEL_STYLES[model_name]
            is_best = model_name == "Gradient Boosting"
            ax.plot(fpr, tpr, linestyle=ls, linewidth=lw,
                    color="#2176ae" if is_best else "#888780",
                    alpha=1.0 if is_best else 0.7,
                    label=f"{model_name}  (AUC={auc_score})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.7, alpha=0.3)
        ax.set_title(f"Class: {CLASS_NAMES[cls]}", fontsize=11)
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, alpha=0.2, linewidth=0.5)

    fig.suptitle("ROC Curves — All models compared per class\n(GBM highlighted in blue)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def save_auc_summary(roc_data: dict, output="auc_summary.csv"):
    rows = []
    for name, class_rocs in roc_data.items():
        rows.append({
            "Model":           name,
            "AUC AHEAD":       class_rocs["A"][2],
            "AUC HALTED":      class_rocs["H"][2],
            "AUC SHARP-LEFT":  class_rocs["L"][2],
            "AUC SHARP-RIGHT": class_rocs["R"][2],
            "Macro AUC":       class_rocs["macro"],
        })
    df = pd.DataFrame(rows).sort_values("Macro AUC", ascending=False)
    print("\n" + "=" * 65)
    print("AUC SUMMARY")
    print("=" * 65)
    print(df.to_string(index=False))
    print("=" * 65)
    df.to_csv(output, index=False)
    print(f"\nSaved: {output}")
    return df


def main(train_path: str, test_path: str):
    X_train, X_test, y_train, y_test_bin = load_data(train_path, test_path)
    models = get_models()
    roc_data = compute_roc(models, X_train, X_test, y_train, y_test_bin)
    plot_per_model(roc_data)
    plot_all_models(roc_data)
    save_auc_summary(roc_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train_balanced.csv")
    parser.add_argument("--test",  default="test.csv")
    args = parser.parse_args()
    main(args.train, args.test)
