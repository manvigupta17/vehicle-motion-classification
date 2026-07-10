import matplotlib.pyplot as plt

# ---- CHANGE THESE VALUES FROM YOUR RESULTS ----
data = [
    ["Accuracy", "0.9791", "0.9665 ± 0.0060"],
    ["Macro F1", "0.9506", "0.9510 ± 0.0100"],
    ["Weighted F1", "0.9790", "0.9668 ± 0.0062"],
    ["F1 AHEAD", "0.9880", "0.9850 ± 0.0035"],
    ["F1 HALTED", "0.9915", "0.9890 ± 0.0020"],
    ["F1 SHARP-LEFT", "0.9000", "0.9200 ± 0.0200"],
    ["F1 SHARP-RIGHT", "0.9300", "0.9450 ± 0.0150"],
    ["Macro AUC (OvR)", "0.9940", "—"],
    ["Train time", "60s", "120s (5 folds)"]
]

columns = ["Metric", "Single Split", "K-Fold (mean ± std)"]

# ---- PLOT ----
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

table = ax.table(
    cellText=data,
    colLabels=columns,
    cellLoc='center',
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.8)

# Header styling
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold')
        cell.set_height(0.12)

# Title
plt.title("Random Forest — Complete Performance Summary", fontsize=13)

plt.tight_layout()
plt.savefig("rf_performance_table.png", dpi=300, bbox_inches='tight')
plt.show()