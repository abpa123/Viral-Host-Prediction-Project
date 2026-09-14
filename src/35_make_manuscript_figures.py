#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt


OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 600
        fig.savefig(OUT / f"{name}.{ext}", **kwargs)
    plt.close(fig)


# ============================================================
# Figure 1: Evolutionary novelty and model generalization
# ============================================================

kmer = read_csv(
    "results/reservoir_baseline_nested_tuning/evaluation_summary.csv"
)
esm = read_csv(
    "results/reservoir_esm2_baseline/evaluation_summary.csv"
)
pn = read_csv(
    "results/reservoir_babayan_pn/evaluation_summary.csv"
)

conditions = [
    ("Matched", "matched_random_370", "matched_random", "matched_random"),
    ("Unseen genus", "genus_holdout_370", "genus_holdout", "genus_holdout"),
    ("Unseen family", "family_holdout_370", "family_holdout", "family_holdout"),
]

models = {}

models["4-mer"] = [
    float(next(
        r["balanced_accuracy"]
        for r in kmer
        if r["representation"] == "4mer_256"
        and r["evaluation"] == k
    ))
    for _, k, _, _ in conditions
]

models["ESM-2"] = [
    float(next(
        r["balanced_accuracy"]
        for r in esm
        if r["evaluation"] == e
    ))
    for _, _, e, _ in conditions
]

models["Phylogenetic neighborhood"] = [
    float(next(
        r["balanced_accuracy"]
        for r in pn
        if r["evaluation"] == p
    ))
    for _, _, _, p in conditions
]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
x = range(len(conditions))

for label, values in models.items():
    ax.plot(
        x,
        [100 * v for v in values],
        marker="o",
        linewidth=1.8,
        markersize=6,
        label=label,
    )

ax.set_xticks(list(x))
ax.set_xticklabels([c[0] for c in conditions])
ax.set_ylabel("Balanced accuracy (%)")
ax.set_ylim(0, 70)
ax.set_title("Reservoir prediction degrades under evolutionary novelty")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "figure1_evolutionary_generalization")


# ============================================================
# Figure 2: Modern BPS reliability
# ============================================================

bps = read_csv(
    "results/modern_bps_reliability/modern_bps_summary.csv"
)

cohort_names = {
    "all_accepted_modern": "All accepted modern\n(n=92)",
    "strict_exact_species_holdout": "Strict new-species holdout\n(n=36)",
}

fig, ax = plt.subplots(figsize=(6.4, 4.4))

positions = [0, 1]
offsets = [-0.12, 0.12]

for i, row in enumerate(bps):
    high = 100 * float(row["high_bps_accuracy"])
    low = 100 * float(row["low_bps_accuracy"])

    high_err = [[
        high - 100 * float(row["high_bps_ci95_low"])
    ], [
        100 * float(row["high_bps_ci95_high"]) - high
    ]]

    low_err = [[
        low - 100 * float(row["low_bps_ci95_low"])
    ], [
        100 * float(row["low_bps_ci95_high"]) - low
    ]]

    ax.errorbar(
        positions[i] + offsets[0],
        high,
        yerr=high_err,
        fmt="o",
        capsize=4,
        markersize=7,
        label="BPS ≥ 0.80" if i == 0 else None,
    )

    ax.errorbar(
        positions[i] + offsets[1],
        low,
        yerr=low_err,
        fmt="s",
        capsize=4,
        markersize=7,
        label="BPS < 0.80" if i == 0 else None,
    )

ax.set_xticks(positions)
ax.set_xticklabels([
    cohort_names[row["cohort"]]
    for row in bps
])
ax.set_ylabel("Prediction accuracy (%)")
ax.set_ylim(0, 105)
ax.set_title("BPS identifies more reliable modern predictions")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "figure2_modern_bps_reliability")


# ============================================================
# Figure 3: Adaptive fine -> broad -> abstain policy
# ============================================================

adaptive = read_csv(
    "results/adaptive_reservoir_policy/adaptive_policy_summary.csv"
)

fig, ax = plt.subplots(figsize=(6.4, 4.8))

for row in adaptive:
    threshold = float(row["threshold"])

    fine_x = 100 * float(row["fine_coverage"])
    fine_y = 100 * float(row["fine_accuracy"])

    adaptive_x = 100 * float(row["adaptive_coverage"])
    adaptive_y = 100 * float(row["adaptive_accuracy"])

    ax.scatter(fine_x, fine_y, marker="o", s=60)
    ax.scatter(adaptive_x, adaptive_y, marker="s", s=60)

    ax.annotate(
        "",
        xy=(adaptive_x, adaptive_y),
        xytext=(fine_x, fine_y),
        arrowprops={"arrowstyle": "->", "linewidth": 1.4},
    )

    ax.text(
        fine_x - 1,
        fine_y + 0.6,
        f"Fine only\nBPS ≥ {threshold:.2f}",
        ha="right",
        va="bottom",
        fontsize=8.5,
    )

    ax.text(
        adaptive_x + 1,
        adaptive_y,
        f"Adaptive\nBPS ≥ {threshold:.2f}",
        ha="left",
        va="center",
        fontsize=8.5,
    )

ax.set_xlabel("Coverage (%)")
ax.set_ylabel("Accuracy among accepted predictions (%)")
ax.set_xlim(35, 87)
ax.set_ylim(86, 96)
ax.set_title("Adaptive resolution expands coverage while preserving accuracy")
ax.grid(alpha=0.2)

save(fig, "figure3_adaptive_policy")


print("Manuscript figures created:")
for path in sorted(OUT.iterdir()):
    print(f"  {path}")