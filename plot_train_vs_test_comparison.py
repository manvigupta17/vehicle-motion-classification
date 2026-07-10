import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =========================
# LOAD YOUR RESULTS
# =========================

# You should create these manually OR from code
# Example structure (replace with your actual values)

models = ["LogReg", "SVM", "RF", "GB", "ANN"]

# ---- TEST RESULTS ----
test_macro = [0.802, 0.9166, 0.9441, 0.9527, 0.9137]
test_acc   = [0.9018, 0.9643, 0.9775, 0.9819, 0.9612]

# ---- TRAIN RESULTS (FILL FROM YOUR CODE) ----
train_macro = [0.85, 0.95, 0.97, 0.98, 0.95]
train_acc   = [0.92, 0.97, 0.99, 0.995, 0.97]

# ---- PER CLASS F1 ----
classes = ["AHEAD", "HALTED", "LEFT", "RIGHT"]

# TEST
test_f1 = {
    "AHEAD": [0.9328, 0.9763, 0.9851, 0.9880, 0.9748],
    "HALTED": [0.9535, 0.9711, 0.9895, 0.9916, 0.9576],
    "LEFT": [0.5969, 0.8702, 0.9091, 0.9062, 0.8702],
    "RIGHT": [0.7248, 0.8488, 0.8927, 0.9249, 0.8523],
}

# TRAIN (FILL FROM YOUR CODE)
train_f1 = {
    "AHEAD": [0.95, 0.98, 0.99, 0.995, 0.98],
    "HALTED": [0.96, 0.98, 0.995, 0.997, 0.98],
    "LEFT": [0.70, 0.90, 0.94, 0.95, 0.88],
    "RIGHT": [0.75, 0.90, 0.95, 0.96, 0.89],
}

# =========================
# 1. MACRO + ACC COMPARISON
# =========================

x = np.arange(len(models))
width = 0.35

plt.figure()
plt.bar(x - width/2, train_macro, width, label="Train Macro F1")
plt.bar(x + width/2, test_macro, width, label="Test Macro F1")

plt.xticks(x, models)
plt.ylabel("Macro F1")
plt.title("Train vs Test Macro F1")
plt.legend()
plt.tight_layout()
plt.savefig("macro_train_vs_test.png", dpi=300)
plt.show()

# =========================
# 2. ACCURACY COMPARISON
# =========================

plt.figure()
plt.bar(x - width/2, train_acc, width, label="Train Accuracy")
plt.bar(x + width/2, test_acc, width, label="Test Accuracy")

plt.xticks(x, models)
plt.ylabel("Accuracy")
plt.title("Train vs Test Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("accuracy_train_vs_test.png", dpi=300)
plt.show()

# =========================
# 3. PER-CLASS F1 (MOST IMPORTANT)
# =========================

for cls in classes:
    plt.figure()
    
    plt.bar(x - width/2, train_f1[cls], width, label="Train")
    plt.bar(x + width/2, test_f1[cls], width, label="Test")

    plt.xticks(x, models)
    plt.ylabel("F1 Score")
    plt.title(f"Train vs Test F1 — {cls}")
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(f"f1_{cls}_train_vs_test.png", dpi=300)
    plt.show()