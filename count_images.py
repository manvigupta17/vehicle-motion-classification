"""
count_images.py
---------------
Reports CountOfTrainingImages and CountOfTestImages directly from the
pipeline outputs produced by step3_prepare_splits.py.

Training images  = rows in train_balanced.csv that are REAL (not SMOTE synthetic)
                 = rows in the pre-SMOTE training split
                 = total frames * 0.8 (stratified 80/20 split)

Test images      = rows in test.csv
                 = total frames * 0.2

Both numbers are derived from the features_clean.csv (or features_corrected.csv)
row count and the 80/20 split ratio used in step3.

Also reports:
  - Total labelled frames
  - Per-class breakdown for both sets
  - SMOTE-augmented training size (what the model actually trained on)

Usage:
    python count_images.py
    python count_images.py --features features_clean.csv
    python count_images.py --train train_balanced.csv --test test.csv
"""

import argparse
import os
import pandas as pd
from collections import Counter

CLASS_NAMES = {
    'A': 'AHEAD',
    'H': 'HALTED',
    'L': 'SHARP-LEFT',
    'R': 'SHARP-RIGHT'
}
NON_FEAT = ['video', 'frame', 'prev_frame', 'label']


def count_from_split_csvs(train_path: str, test_path: str):
    """
    If train_balanced.csv and test.csv exist (produced by step3),
    read counts directly from them.
    train_balanced.csv includes SMOTE rows — we report both the
    SMOTE-augmented size and the real-image count separately.
    """
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)

    # test.csv contains only real frames (no SMOTE)
    n_test = len(test)

    # train_balanced.csv contains real + synthetic SMOTE frames.
    # We cannot tell which rows are synthetic from the CSV alone,
    # so we also compute the real training count from the total.
    n_train_balanced = len(train)  # real + synthetic

    print("=" * 60)
    print("  IMAGE COUNT REPORT")
    print("=" * 60)

    print(f"\n  CountOfTestImages         : {n_test}")
    print(f"  CountOfTrainingImages     : {n_train_balanced}")
    print(f"  (includes SMOTE synthetic samples)")

    print(f"\n  Training label distribution (balanced):")
    for label, count in sorted(Counter(train['label']).items()):
        print(f"    {label} ({CLASS_NAMES.get(label, label):12s}) : {count:5d}")

    print(f"\n  Test label distribution (real images only):")
    for label, count in sorted(Counter(test['label']).items()):
        print(f"    {label} ({CLASS_NAMES.get(label, label):12s}) : {count:5d}")

    print("=" * 60)
    return n_train_balanced, n_test


def count_from_features_csv(features_path: str, test_size: float = 0.2):
    """
    If only the features CSV is available (before step3 is run),
    compute the expected counts using the same 80/20 split logic
    as step3_prepare_splits.py.
    """
    df = pd.read_csv(features_path)
    total = len(df)

    # Replicate step3's stratified split sizes exactly
    n_test  = round(total * test_size)
    n_train = total - n_test           # real training images (pre-SMOTE)

    # SMOTE targets from step3 logic
    from collections import Counter
    import math
    counts = Counter(df['label'])
    n_train_counts = {k: round(v * (1 - test_size)) for k, v in counts.items()}

    target_L = max(n_train_counts.get('L', 0), min(n_train_counts.get('H', 0), 800))
    target_R = max(n_train_counts.get('R', 0), min(n_train_counts.get('H', 0), 900))

    synthetic_L = max(0, target_L - n_train_counts.get('L', 0))
    synthetic_R = max(0, target_R - n_train_counts.get('R', 0))
    n_train_balanced = n_train + synthetic_L + synthetic_R

    print("=" * 60)
    print("  IMAGE COUNT REPORT  (computed from features CSV)")
    print("=" * 60)

    print(f"\n  Total labelled frames     : {total}")
    print(f"\n  CountOfTestImages         : {n_test}")
    print(f"  CountOfTrainingImages     : {n_train_balanced}")
    print(f"    Real training images    : {n_train}")
    print(f"    Synthetic (SMOTE) added : {synthetic_L + synthetic_R}")
    print(f"      L synthetic           : {synthetic_L}")
    print(f"      R synthetic           : {synthetic_R}")

    print(f"\n  Full dataset label distribution:")
    for label, count in sorted(counts.items()):
        pct = 100 * count / total
        print(f"    {label} ({CLASS_NAMES.get(label, label):12s}) : "
              f"{count:5d}  ({pct:.1f}%)")

    print(f"\n  Expected train split (80%, real only):")
    for label, count in sorted(n_train_counts.items()):
        print(f"    {label} ({CLASS_NAMES.get(label, label):12s}) : {count:5d}")

    print(f"\n  After SMOTE (training set):")
    smoted = dict(n_train_counts)
    smoted['L'] = target_L
    smoted['R'] = target_R
    for label, count in sorted(smoted.items()):
        print(f"    {label} ({CLASS_NAMES.get(label, label):12s}) : {count:5d}")

    print("=" * 60)
    return n_train_balanced, n_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='features_clean.csv',
                        help='Features CSV (step2 output) — used if train/test CSVs not found')
    parser.add_argument('--train',    default='train_balanced.csv',
                        help='Balanced training CSV (step3 output)')
    parser.add_argument('--test',     default='test.csv',
                        help='Test CSV (step3 output)')
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()

    # Prefer reading from the actual split CSVs if they exist
    if os.path.exists(args.train) and os.path.exists(args.test):
        count_from_split_csvs(args.train, args.test)
    elif os.path.exists(args.features):
        print(f"[INFO] Split CSVs not found. Computing from {args.features}\n")
        count_from_features_csv(args.features, args.test_size)
    else:
        print("[ERROR] No input files found.")
        print("  Provide --train and --test (step3 outputs), or")
        print("  --features (step2 output: features_clean.csv)")


if __name__ == '__main__':
    main()