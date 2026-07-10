import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import numpy as np
import joblib

# =========================
# LOAD DATA
# =========================
import pandas as pd

train = pd.read_csv("train_balanced.csv")
test = pd.read_csv("test.csv")

# Split features and labels
X_train = train.drop(columns=["label"])
y_train = train["label"]

X_test = test.drop(columns=["label"])
y_test = test["label"]

# =========================
# LOAD MODEL
# =========================
model = joblib.load("best_model.pkl")

# =========================
# BINARIZE LABELS
# =========================
classes = sorted(y_train.unique())

y_train_bin = label_binarize(y_train, classes=classes)
y_test_bin = label_binarize(y_test, classes=classes)

# =========================
# PREDICT PROBABILITIES
# =========================
y_train_proba = model.predict_proba(X_train)
y_test_proba = model.predict_proba(X_test)

# =========================
# PLOT ROC (ALL CLASSES)
# =========================
plt.figure(figsize=(8,6))

for i, cls in enumerate(classes):

    # TRAIN
    fpr_tr, tpr_tr, _ = roc_curve(y_train_bin[:, i], y_train_proba[:, i])
    auc_tr = auc(fpr_tr, tpr_tr)

    # TEST
    fpr_te, tpr_te, _ = roc_curve(y_test_bin[:, i], y_test_proba[:, i])
    auc_te = auc(fpr_te, tpr_te)

    # Plot
    plt.plot(fpr_te, tpr_te, label=f"{cls} Test (AUC={auc_te:.3f})")
    plt.plot(fpr_tr, tpr_tr, linestyle='--', label=f"{cls} Train (AUC={auc_tr:.3f})")

# Random baseline
plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Train vs Test (All Classes)")
plt.legend(fontsize=8)
plt.tight_layout()

plt.savefig("roc_train_vs_test_all.png", dpi=300)
plt.show()