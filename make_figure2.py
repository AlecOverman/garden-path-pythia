import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Load the garden-path effect for each verb at each checkpoint (made by analyze.py)
df = pd.read_csv("gp_effect_by_item.csv")

# Two panels: one checkpoint where the relationship is strongest, and the final model
steps_to_plot = [5000, 143000]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, step in zip(axes, steps_to_plot):
    data = df[df["step"] == step]

    # One dot per verb, colored by verb type
    for bias in ["DO", "SC"]:
        group = data[data["verb_bias"] == bias]
        ax.scatter(group["bias_score"], group["gp_crit"], label=f"{bias}-bias", s=30)

    # Correlation between bias score and garden-path effect across all 32 verbs
    r, p = stats.pearsonr(data["bias_score"], data["gp_crit"])

    # Best-fit line
    slope, intercept = np.polyfit(data["bias_score"], data["gp_crit"], 1)
    xs = np.linspace(-0.9, 1, 10)
    ax.plot(xs, slope * xs + intercept, color="gray", linewidth=1)

    ax.axhline(0, color="lightgray", linewidth=0.8)
    ax.axvline(0, color="lightgray", linewidth=0.8)
    p_text = "p < .001" if p < 0.001 else f"p = {p:.3f}"
    ax.set_title(f"Step {step:,}  (r = {r:.2f}, {p_text})")
    ax.set_xlabel("Garnsey bias score (DO − SC)")

axes[0].set_ylabel("Garden-path effect at 'was' (bits)")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig("figures/figure2_bias_scatter.png", dpi=200)
print("Saved figures/figure2_bias_scatter.png")
