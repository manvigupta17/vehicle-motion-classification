import pandas as pd
import matplotlib.pyplot as plt

# Example values (replace with your actual CSV if needed)
data = {
    "Model": ["GBM", "RF", "SVM", "ANN", "LR"],
    "Split_F1": [0.9527, 0.9441, 0.9166, 0.9137, 0.8020],
    "KFold_F1": [0.9400, 0.9363, 0.8964, 0.9070, 0.8045]
}

df = pd.DataFrame(data)

# Compute delta
df["Delta"] = df["KFold_F1"] - df["Split_F1"]

# Plot
plt.figure()
plt.bar(df["Model"], df["Delta"])

plt.axhline(0)  # baseline

plt.title("Delta: K-Fold vs Single Split (Macro F1)")
plt.xlabel("Models")
plt.ylabel("Delta (KFold - Split)")

# Add values on bars
for i, v in enumerate(df["Delta"]):
    plt.text(i, v, f"{v:.3f}", ha='center')

plt.tight_layout()
plt.show()