"""
step6_compare_methods.py
-------------------------
Compares single train/test split vs Stratified K-Fold side by side.

Reads from already-produced CSVs:
    model_comparison.csv   (from step4_train_compare.py)
    kfold_summary.csv      (from step5_kfold_evaluation.py)

Outputs:
    method_comparison.csv              full side-by-side table
    method_comparison_macro_f1.png     macro F1 grouped bar chart
    method_comparison_per_class.png    per-class F1 grid (2×2)
    method_comparison_delta.png        difference plot (K-Fold − Split)

Usage:
    python step6_compare_methods.py \
        --split model_comparison.csv \
        --kfold kfold_summary.csv
"""

import argparse
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODEL_ORDER = [
    "Logistic Regression",
    "SVM (RBF)",
    "Random Forest",
    "Gradient Boosting",
    "Shallow ANN",
]


def load_split(path: str) -> dict:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "Model" in df.columns:
        df = df.rename(columns={"Model": "model"})
    out = {}
    for _, row in df.iterrows():
        out[row["model"].strip()] = {
            "macro_f1":  row["Macro F1"],
            "f1_AHEAD":  row["F1 AHEAD"],
            "f1_HALTED": row["F1 HALTED"],
            "f1_L":      row["F1 SHARP-LEFT"],
            "f1_R":      row["F1 SHARP-RIGHT"],
        }
    return out


def load_kfold(path: str) -> dict:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    out = {}
    for _, row in df.iterrows():
        out[row["model"].strip()] = {
            "macro_f1":     row["macro_f1_mean"],
            "macro_f1_std": row["macro_f1_std"],
            "f1_AHEAD":     row["f1_AHEAD_mean"],
            "f1_HALTED":    row["f1_HALTED_mean"],
            "f1_L":         row["f1_SHARP_LEFT_mean"],
            "f1_L_std":     row["f1_SHARP_LEFT_std"],
            "f1_R":         row["f1_SHARP_RIGHT_mean"],
            "f1_R_std":     row["f1_SHARP_RIGHT_std"],
        }
    return out


def build_table(split_res: dict, kfold_res: dict) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        if model not in split_res or model not in kfold_res:
            print(f"  [WARN] {model} missing from one CSV — skipped")
            continue
        s, k = split_res[model], kfold_res[model]
        rows.append({
            "Model":                     model,
            "Split — Macro F1":          s["macro_f1"],
            "Split — F1 AHEAD":          s["f1_AHEAD"],
            "Split — F1 HALTED":         s["f1_HALTED"],
            "Split — F1 SHARP-LEFT":     s["f1_L"],
            "Split — F1 SHARP-RIGHT":    s["f1_R"],
            "KFold — Macro F1":          k["macro_f1"],
            "KFold — Macro F1 std":      k["macro_f1_std"],
            "KFold — F1 AHEAD":          k["f1_AHEAD"],
            "KFold — F1 HALTED":         k["f1_HALTED"],
            "KFold — F1 SHARP-LEFT":     k["f1_L"],
            "KFold — F1 SHARP-LEFT std": k["f1_L_std"],
            "KFold — F1 SHARP-RIGHT":    k["f1_R"],
            "KFold — F1 SHARP-RIGHT std":k["f1_R_std"],
            "Δ Macro F1":                round(k["macro_f1"] - s["macro_f1"], 4),
            "Δ F1 SHARP-LEFT":           round(k["f1_L"] - s["f1_L"], 4),
            "Δ F1 SHARP-RIGHT":          round(k["f1_R"] - s["f1_R"], 4),
        })
    return pd.DataFrame(rows)


def plot_macro_f1(df: pd.DataFrame, output="method_comparison_macro_f1.png"):
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_s = ax.bar(x - width / 2, df["Split — Macro F1"], width,
                    label="Single split (SMOTE before split)",
                    color="#2176ae", alpha=0.85)
    bars_k = ax.bar(x + width / 2, df["KFold — Macro F1"], width,
                    label="K-Fold (SMOTE inside fold)",
                    color="#1d9e75", alpha=0.85,
                    yerr=df["KFold — Macro F1 std"], capsize=4,
                    error_kw={"linewidth": 1, "color": "#085041"})

    for bar in bars_s:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)
    for bar, std in zip(bars_k, df["KFold — Macro F1 std"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.006,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_title("Macro F1 — Single Split vs K-Fold (with std error bars)", fontsize=12)
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0.75, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
    ax.axhline(0.9, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def plot_per_class(df: pd.DataFrame, output="method_comparison_per_class.png"):
    classes = [
        ("AHEAD",       "Split — F1 AHEAD",      "KFold — F1 AHEAD",      None),
        ("HALTED",      "Split — F1 HALTED",      "KFold — F1 HALTED",     None),
        ("SHARP-LEFT",  "Split — F1 SHARP-LEFT",  "KFold — F1 SHARP-LEFT", "KFold — F1 SHARP-LEFT std"),
        ("SHARP-RIGHT", "Split — F1 SHARP-RIGHT", "KFold — F1 SHARP-RIGHT","KFold — F1 SHARP-RIGHT std"),
    ]
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (cls_name, split_col, kfold_col, std_col) in zip(axes.flatten(), classes):
        k_stds = df[std_col].tolist() if std_col and std_col in df.columns else [0] * len(models)
        ax.bar(x - width / 2, df[split_col], width,
               label="Single split", color="#2176ae", alpha=0.85)
        ax.bar(x + width / 2, df[kfold_col], width,
               label="K-Fold", color="#1d9e75", alpha=0.85,
               yerr=k_stds, capsize=3, error_kw={"linewidth": 0.8, "color": "#085041"})
        ax.set_title(f"F1 — {cls_name}", fontsize=10)
        ax.set_ylim(0.6, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=8)
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
        ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    fig.suptitle("Per-class F1 — Single Split vs K-Fold", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def plot_delta(df: pd.DataFrame, output="method_comparison_delta.png"):
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25
    delta_cols = [
        ("Macro F1",    "Δ Macro F1",         "#2176ae"),
        ("SHARP-LEFT",  "Δ F1 SHARP-LEFT",    "#b66d0d"),
        ("SHARP-RIGHT", "Δ F1 SHARP-RIGHT",   "#888780"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (label, col, color) in enumerate(delta_cols):
        vals = df[col].tolist()
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label=f"Δ {label}", color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            if abs(h) > 0.001:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (0.001 if h >= 0 else -0.004),
                        f"{h:+.4f}", ha="center",
                        va="bottom" if h >= 0 else "top", fontsize=7.5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Δ F1 = K-Fold minus Single Split\n"
                 "(positive = K-Fold higher,  negative = Split was optimistic)",
                 fontsize=11)
    ax.set_ylabel("Δ F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def main(split_path: str, kfold_path: str):
    split_res = load_split(split_path)
    kfold_res = load_kfold(kfold_path)
    df = build_table(split_res, kfold_res)

    print("\n" + "=" * 90)
    print("METHOD COMPARISON — Single Split vs K-Fold")
    print("=" * 90)
    cols = ["Model",
            "Split — Macro F1", "KFold — Macro F1", "KFold — Macro F1 std", "Δ Macro F1",
            "Split — F1 SHARP-LEFT", "KFold — F1 SHARP-LEFT", "Δ F1 SHARP-LEFT",
            "Split — F1 SHARP-RIGHT", "KFold — F1 SHARP-RIGHT", "Δ F1 SHARP-RIGHT"]
    print(df[cols].to_string(index=False))
    print("=" * 90)
    print("\nInterpretation: Δ > 0 → K-Fold higher (split may be lucky)\n"
          "                Δ < 0 → Split was optimistic (SMOTE leakage)\n"
          "                Δ ≈ 0 → Both methods agree (most trustworthy)\n")

    df.to_csv("method_comparison.csv", index=False)
    print("Saved: method_comparison.csv")

    plot_macro_f1(df)
    plot_per_class(df)
    plot_delta(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="model_comparison.csv")
    parser.add_argument("--kfold", default="kfold_summary.csv")
    args = parser.parse_args()
    main(args.split, args.kfold)
