import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("surprisal_by_checkpoint.csv")

# Put the "no that" and "that" versions of each verb side by side
wide = df.pivot_table(index=["step", "frame_id", "verb", "verb_bias", "bias_score"],
                      columns="has_that",
                      values=["crit_surprisal", "spill_surprisal"]).reset_index()
wide.columns = ["_".join(c).strip("_") for c in wide.columns]

# Garden-path effect = surprisal without "that" minus with "that"
wide["gp_crit"] = wide["crit_surprisal_no"] - wide["crit_surprisal_yes"]
wide["gp_spill"] = wide["spill_surprisal_no"] - wide["spill_surprisal_yes"]
wide.to_csv("gp_effect_by_item.csv", index=False)

summary = wide.groupby(["step", "verb_bias"])[["gp_crit", "gp_spill"]].agg(["mean", "sem"])
print(summary.round(2))
summary.to_csv("gp_effect_summary.csv")

# Plot the critical-word effect
s = wide.groupby(["step", "verb_bias"])["gp_crit"].agg(["mean", "sem"]).reset_index()
for bias, g in s.groupby("verb_bias"):
    plt.errorbar(g["step"] + 1, g["mean"], yerr=g["sem"], label=f"{bias}-bias", marker="o", capsize=3)
plt.xscale("log")
plt.axhline(0, color="gray", linewidth=0.8)
plt.xlabel("Training step (+1, log scale)")
plt.ylabel("Garden-path effect at 'was' (bits)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/gp_effect_by_checkpoint.png", dpi=200)
print("Saved figures/gp_effect_by_checkpoint.png")