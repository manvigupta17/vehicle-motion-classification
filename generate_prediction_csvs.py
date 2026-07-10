"""
generate_prediction_csvs.py
---------------------------
Generates two CSV files required for submission:

    train_predictions.csv
    test_predictions.csv

Each row contains:
    - file_name        : image filename (e.g. 000005.png)
    - video_id         : which video folder the frame belongs to
    - actual_label     : ground truth label (A / H / L / R)
    - predicted_label  : model prediction
    - <feature columns>: all final feature vectors used by the model

The model used is Gradient Boosting (best model).
The split is identical to step3 (80/20 stratified, random_state=42).

Usage:
    python generate_prediction_csvs.py
    python generate_prediction_csvs.py --features features_clean.csv
"""

import argparse
import warnings
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

NON_FEAT = ['video', 'frame', 'prev_frame', 'label']


def main(features_path: str):
    # ── Load data ─────────────────────────────────────────────────────────
    df = pd.read_csv(features_path)
    feat_cols = [c for c in df.columns if c not in NON_FEAT]

    X = df[feat_cols].values
    y = df['label'].values

    # ── Stratified split (identical to step3) ─────────────────────────────
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index.values,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print(f"Train rows : {len(X_train)}")
    print(f"Test rows  : {len(X_test)}")

    # ── SMOTE on train only ───────────────────────────────────────────────
    counts   = Counter(y_train)
    strategy = {
        'A': counts['A'],
        'H': counts['H'],
        'L': max(counts['L'], min(counts['H'], 800)),
        'R': max(counts['R'], min(counts['H'], 900)),
    }
    smote = SMOTE(
        sampling_strategy=strategy,
        k_neighbors=min(5, min(counts.values()) - 1),
        random_state=42
    )
    X_tr_bal, y_tr_bal = smote.fit_resample(X_train, y_train)

    # ── Train GBM (best model) ────────────────────────────────────────────
    print("Training Gradient Boosting...")
    gbm = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=5, subsample=0.8, random_state=42
        ))
    ])
    gbm.fit(X_tr_bal, y_tr_bal)
    print("Done.")

    # ── Predict on original (real) train and test sets ────────────────────
    y_pred_train = gbm.predict(X_train)
    y_pred_test  = gbm.predict(X_test)

    # ── Get the scaled feature vectors actually seen by the classifier ────
    # (StandardScaler output = final features passed to GBM)
    scaler        = gbm.named_steps['scaler']
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── Build output DataFrames ───────────────────────────────────────────
    def build_df(indices, X_scaled, y_actual, y_pred):
        meta = df.loc[indices, ['video', 'frame', 'prev_frame']].reset_index(drop=True)

        result = pd.DataFrame()
        result['file_name']       = meta['frame'].values
        result['video_id']        = meta['video'].values
        result['actual_label']    = y_actual
        result['predicted_label'] = y_pred

        # Append scaled feature vectors (columns named feat_0, feat_1, ...)
        feat_df = pd.DataFrame(
            X_scaled,
            columns=[f'feat_{c}' for c in feat_cols]
        )
        result = pd.concat([result.reset_index(drop=True),
                            feat_df.reset_index(drop=True)], axis=1)
        return result

    train_df = build_df(idx_train, X_train_scaled, y_train, y_pred_train)
    test_df  = build_df(idx_test,  X_test_scaled,  y_test,  y_pred_test)

    # ── Save ──────────────────────────────────────────────────────────────
    train_df.to_csv('train_predictions.csv', index=False)
    test_df.to_csv('test_predictions.csv',   index=False)

    print(f"\nSaved: train_predictions.csv  shape={train_df.shape}")
    print(f"Saved: test_predictions.csv   shape={test_df.shape}")

    # ── Quick summary ─────────────────────────────────────────────────────
    from sklearn.metrics import accuracy_score, f1_score
    print("\n--- Train set ---")
    print(f"  Accuracy : {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"  Macro F1 : {f1_score(y_train, y_pred_train, average='macro'):.4f}")
    print(f"  Columns  : file_name, video_id, actual_label, predicted_label + "
          f"{len(feat_cols)} feature columns")

    print("\n--- Test set ---")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred_test):.4f}")
    print(f"  Macro F1 : {f1_score(y_test, y_pred_test, average='macro'):.4f}")
    print(f"  Columns  : file_name, video_id, actual_label, predicted_label + "
          f"{len(feat_cols)} feature columns")

    print("\nColumn order in both CSVs:")
    print("  file_name | video_id | actual_label | predicted_label | "
          "feat_<name> x", len(feat_cols))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='features_clean.csv',
                        help='Features CSV (step2 output)')
    args = parser.parse_args()
    main(args.features)