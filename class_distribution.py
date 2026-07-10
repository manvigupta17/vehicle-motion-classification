import pandas as pd
import matplotlib.pyplot as plt

# Load your dataset (change path if needed)
df = pd.read_csv("features_raw.csv")   # or features_raw.csv

# Count class distribution
class_counts = df["label"].value_counts().sort_index()

# Optional: Map labels to names (if needed)
label_map = {
    0: "HALTED",
    1: "SHARP-LEFT",
    2: "AHEAD",
    3: "SHARP-RIGHT"
}

class_names = [label_map.get(i, str(i)) for i in class_counts.index]

# Plot
plt.figure()
plt.bar(class_names, class_counts.values)

# Labels
plt.xlabel("Classes")
plt.ylabel("Number of Samples")
plt.title("Class Distribution")

# Add values on top of bars
for i, v in enumerate(class_counts.values):
    plt.text(i, v + 20, str(v), ha='center')

plt.tight_layout()
plt.show()