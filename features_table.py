import matplotlib.pyplot as plt

# Data
columns = ["Feature Group", "Examples", "Purpose"]

data = [
    ["Global Difference", "mean_diff, nonzero_ratio", "Detect movement"],
    ["Spatial Zones", "top_mean, left_mean", "Locate motion"],
    ["Direction", "shift_x, shift_y", "Motion direction"],
    ["Asymmetry", "lr_asymmetry", "Left vs Right"],
    ["Gradients", "delta_gx, delta_gy", "Edge movement"],
    ["Texture", "LBP, GLCM", "Scene variation"],
    ["Edges", "canny_diff", "Boundary detection"],
    ["Brightness", "HSV features", "Illumination"],
    ["Temporal", "rolling std, delta_shift", "Motion trend"]
]

# Create figure
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')

# Create table
table = ax.table(
    cellText=data,
    colLabels=columns,
    cellLoc='center',
    loc='center'
)

# Styling
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

# Header styling
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold')
        cell.set_height(0.12)

# Title
plt.title("Feature Categories and Their Roles", fontsize=14)

plt.tight_layout()

# Save high-quality image
plt.savefig("feature_table.png", dpi=300, bbox_inches='tight')

plt.show()