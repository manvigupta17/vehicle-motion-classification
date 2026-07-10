import matplotlib.pyplot as plt

# Create figure
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')

# Title
plt.text(
    0.02, 0.85,
    "Dimensional Reduction",
    fontsize=28,
    fontweight='bold'
)

# Bullet points
points = [
    "Curse of dimensionality",
    "Correlated features lead to variance inflation",
    "Dimensional Reduction – drop features with high correlation (>0.93)",
    "",
    "Results"
]

y = 0.65
for p in points:
    if p == "Results":
        plt.text(0.05, y, f"• {p}", fontsize=16, fontweight='bold')
    elif p == "":
        y -= 0.1
        continue
    else:
        plt.text(0.05, y, f"• {p}", fontsize=16)
    y -= 0.1

# Optional border (like your slide)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(2)

# Save
plt.savefig("dimensional_reduction_slide.png", dpi=300, bbox_inches='tight')

plt.show()