import pandas as pd
import joblib
import numpy as np

# Load data
df = pd.read_csv("features_clean.csv")

# Keep only numeric features
X = df.select_dtypes(include=[np.number])

# Load pipeline
from step3_prepare_splits import FeatureCleaner   # IMPORTANT
pipe = joblib.load("feature_pipeline.pkl")

cleaner = pipe.named_steps["cleaner"]

# Get kept features
kept = set(cleaner.cols_to_keep_)

# All features
all_features = set(X.columns)

# Removed features
removed = sorted(list(all_features - kept))

print("Total features BEFORE:", len(all_features))
print("Total features AFTER:", len(kept))
print("\nREMOVED FEATURES:\n")

for f in removed:
    print(f)