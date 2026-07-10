import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np

class FeatureCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names=None, corr_threshold=0.93):
        self.feature_names = feature_names
        self.corr_threshold = corr_threshold

    def fit(self, X, y=None):
        df = pd.DataFrame(X, columns=self.feature_names)
        corr = df.corr().abs()

        keep = []
        dropped = []

        for col in df.columns:
            if col in dropped:
                continue
            if keep and any(corr.loc[col, k] > self.corr_threshold for k in keep if k in corr.columns):
                dropped.append(col)
                continue
            keep.append(col)

        self.cols_to_keep_ = [c for c in self.feature_names if c not in dropped]
        self.keep_idx_ = [self.feature_names.index(c) for c in self.cols_to_keep_]

        return self

    def transform(self, X, y=None):
        return X[:, self.keep_idx_]
# =========================
# CONFIG (CHANGE PATHS HERE)
# =========================
RAW_FILE = "features_clean.csv"   # or features_raw.csv (preferred for BEFORE)
PIPELINE_FILE = "feature_pipeline.pkl"

OUTPUT_DIR = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# LOAD DATA
# =========================
print("Loading dataset...")
df = pd.read_csv(RAW_FILE)

# Drop non-feature columns
X = df.select_dtypes(include=[np.number])

print(f"Total features before cleaning: {X.shape[1]}")


# =========================
# FUNCTION: PLOT HEATMAP
# =========================
def plot_heatmap(corr, title, filename, show_labels=False):
    plt.figure(figsize=(10, 8))
    
    plt.imshow(corr)
    plt.colorbar()
    plt.title(title)

    if show_labels:
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=6)
        plt.yticks(range(len(corr.columns)), corr.columns, fontsize=6)
    else:
        plt.xticks([])
        plt.yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


# =========================
# BEFORE CLEANING
# =========================
print("Computing correlation (before cleaning)...")
corr_before = X.corr()

plot_heatmap(
    corr_before,
    "Correlation Matrix (Before Cleaning)",
    "corr_before.png",
    show_labels=False
)


# =========================
# APPLY FEATURE CLEANER
# =========================
print("Loading pipeline...")
pipe = joblib.load(PIPELINE_FILE)

cleaner = pipe.named_steps["cleaner"]

# Get final selected columns
final_features = cleaner.cols_to_keep_

print(f"Total features after cleaning: {len(final_features)}")

# Filter dataset
X_clean = X[final_features]


# =========================
# AFTER CLEANING
# =========================
print("Computing correlation (after cleaning)...")
corr_after = X_clean.corr()

plot_heatmap(
    corr_after,
    "Correlation Matrix (After Cleaning)",
    "corr_after.png",
    show_labels=False
)


# =========================
# HIGH CORRELATION VISUAL
# =========================
print("Plotting high correlation mask...")
high_corr = (np.abs(corr_before) > 0.93).astype(int)

plt.figure(figsize=(10, 8))
plt.imshow(high_corr)
plt.colorbar()
plt.title("Highly Correlated Features (|r| > 0.93)")
plt.xticks([])
plt.yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "high_corr.png"), dpi=300)
plt.close()


# =========================
# DONE
# =========================
print("\nPlots saved in 'plots/' folder:")
print(" - corr_before.png")
print(" - corr_after.png")
print(" - high_corr.png")

print("\nDONE ✅")