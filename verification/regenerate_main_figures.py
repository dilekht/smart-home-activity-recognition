#!/usr/bin/env python3
"""
regenerate_main_figures.py — Regenerates Figures 1, 2, and 8
using the CORRECTED (causal, leakage-fixed) Table 7 numbers, matching the
original figures' visual style so they can directly replace the current
versions in main.tex.

Figures 3-6 (ablation, lag-sensitivity, temporal CV, per-class F1) are NOT
regenerated here -- those require re-running the ablation study, lag
sweep, and 5-fold CV using the corrected 60-feature causal pipeline
(paper_features.py), which hasn't been done yet. Figure 7 (conflict
matrix) is deterministic and unaffected by the leakage fix, so the
original is still valid.

Hardcoded values below come directly from step10_final_summary.py's
consolidated results (results/final_comparison_table.csv). If you rerun
the verification pipeline and get different numbers, update CORRECTED
and TRAIN_TIME below to match, or better: read directly from the CSV
(see load_from_csv() for an alternative entry point).

USAGE:
  python regenerate_main_figures.py --out_dir figures
  # or, to load numbers from the actual CSV instead of the hardcoded dict:
  python regenerate_main_figures.py --out_dir figures --from_csv results/final_comparison_table.csv
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_ORDER = ["GLM", "XGBoost", "LightGBM", "RandomForest"]
COLORS = {"GLM": "#4878CF", "XGBoost": "#E8824B", "LightGBM": "#6ACC65", "RandomForest": "#D65F5F"}

# Corrected (causal) accuracy values -- see docstring for provenance.
# LightGBM A-R1 is the flagged best-validated-single-seed value, not an
# ensemble average (see Section 3.4.3 addendum).
CORRECTED = {
    "GLM":          {"A_R1": 91.53, "A_R2": 90.15, "B_R1": 97.26, "B_R2": 95.91},
    "XGBoost":      {"A_R1": 99.37, "A_R2": 97.83, "B_R1": 99.86, "B_R2": 98.30},
    "LightGBM":     {"A_R1": 97.98, "A_R2": 99.18, "B_R1": 99.81, "B_R2": 98.61},
    "RandomForest": {"A_R1": 99.38, "A_R2": 98.00, "B_R1": 99.93, "B_R2": 98.68},
}
FLAGGED_CELLS = {("LightGBM", "A_R1")}

TRAIN_TIME = {  # single-seed seconds, summed across all 4 splits per model
    "GLM": 3652, "XGBoost": 1889, "LightGBM": 2357, "RandomForest": 425,
}

# Interpretability score used for Figure 8 (1=opaque black-box, 4=fully
# interpretable coefficients) -- unchanged from the original pipeline's
# categorisation, not affected by the leakage fix.
INTERPRETABILITY = {"GLM": 4, "LightGBM": 2, "XGBoost": 2, "RandomForest": 1}
INTERP_LABELS = {1: "Opaque", 2: "Low", 3: "Medium", 4: "Full"}


def load_from_csv(path):
    """Alternative to the hardcoded CORRECTED dict: read directly from
    step10_final_summary.py's exported CSV."""
    data = {m: {} for m in MODEL_ORDER}
    flagged = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = f"{row['House']}_{row['Resident']}"
            model = row["Model"]
            if model in data:
                data[model][key] = float(row["Corrected"])
                if row["Flagged"] == "True":
                    flagged.add((model, key))
    return data, flagged


def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def fig1_comparative(data, flagged, out_dir):
    """Grouped bar chart matching the original Fig.1 style: solid=R1,
    hatched=R2, one subplot per house."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Comparative ML Results — ARAS Dataset (Temporal Split, Corrected Features)",
                fontsize=12, fontweight="bold")

    for ax, house in zip(axes, ["A", "B"]):
        x = np.arange(len(MODEL_ORDER))
        w = 0.35
        for i, res in enumerate(["R1", "R2"]):
            key = f"{house}_{res}"
            vals = [data[m][key] for m in MODEL_ORDER]
            bars = ax.bar(x + i * w - w / 2, vals, w, label=f"Resident {i+1}",
                          color=[COLORS[m] for m in MODEL_ORDER],
                          hatch="" if i == 0 else "////", alpha=0.85,
                          edgecolor="black", linewidth=0.5)
            for j, (bar, v, m) in enumerate(zip(bars, vals, MODEL_ORDER)):
                label = f"{v:.2f}%"
                if (m, key) in flagged:
                    label += "*"
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, label,
                       ha="center", va="bottom", fontsize=7)

        ax.set_title(f"House {house} — Model Accuracy Comparison")
        ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(60, 102)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig1_comparative_results_corrected.png")


def fig2_heatmap(data, flagged, out_dir):
    """Heatmap matching the original Fig.2 style."""
    mat = np.array([[data[m][f"{h}_{r}"] for h in ["A", "B"] for r in ["R1", "R2"]]
                    for m in MODEL_ORDER])

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(mat, cmap="YlGn", vmin=85, vmax=100, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(["A-r1", "A-r2", "B-r1", "B-r2"])
    ax.set_yticks(range(len(MODEL_ORDER))); ax.set_yticklabels(MODEL_ORDER)

    combo_keys = ["A_R1", "A_R2", "B_R1", "B_R2"]
    for i, m in enumerate(MODEL_ORDER):
        for j, key in enumerate(combo_keys):
            v = mat[i, j]
            label = f"{v:.2f}"
            if (m, key) in flagged:
                label += "*"
            ax.text(j, i, label, ha="center", va="center",
                   color="black" if v < 95 else "white", fontsize=10)

    plt.colorbar(im, ax=ax, label="Accuracy (%)")
    ax.set_title("Performance Heatmap — Accuracy (%) across All Conditions\n"
                "(Corrected Features)", fontweight="bold")
    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig2_performance_heatmap_corrected.png")


def fig8_accuracy_vs_interpretability(data, flagged, out_dir):
    """Scatter plot matching the original Fig.8 style. Labels are staggered
    when models share the same interpretability score and near-identical
    accuracy (e.g. XGBoost/LightGBM both at 'Low' interpretability, only
    ~0.06pp apart), which otherwise causes overlapping annotation text."""
    fig, ax = plt.subplots(figsize=(7, 6))

    avgs = {m: np.mean(list(data[m].values())) for m in MODEL_ORDER}

    # Group models by interpretability score to detect crowding
    from collections import defaultdict
    by_x = defaultdict(list)
    for m in MODEL_ORDER:
        by_x[INTERPRETABILITY[m]].append(m)

    # Assign vertical stagger offsets within each x-group, ordered by accuracy
    # so labels fan out top-to-bottom without overlapping
    label_offsets = {}
    for x, models in by_x.items():
        models_sorted = sorted(models, key=lambda m: -avgs[m])
        n = len(models_sorted)
        for i, m in enumerate(models_sorted):
            if n == 1:
                label_offsets[m] = (10, 8)
            else:
                # fan out: first model label goes up-right, subsequent ones
                # step further right and progressively lower to clear the
                # marker and each other
                label_offsets[m] = (14 + 20 * i, 10 - 26 * i)

    for m in MODEL_ORDER:
        avg = avgs[m]
        has_flag = any((m, k) in flagged for k in data[m])
        label_suffix = "*" if has_flag else ""
        ax.scatter(INTERPRETABILITY[m], avg, s=300, color=COLORS[m],
                  zorder=5, edgecolor="black", linewidth=0.7)
        ax.annotate(f"{m}{label_suffix}\n{avg:.2f}%",
                   (INTERPRETABILITY[m], avg),
                   textcoords="offset points", xytext=label_offsets[m],
                   fontsize=9,
                   arrowprops=dict(arrowstyle="-", color="grey", lw=0.6,
                                  shrinkA=8, shrinkB=2))

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([INTERP_LABELS[i] for i in [1, 2, 3, 4]])
    ax.set_xlim(0.5, 4.8)
    ax.set_xlabel("Interpretability (1=Opaque → 4=Fully Interpretable)")
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Accuracy vs Interpretability Trade-off\n(Corrected Features)",
                fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig8_accuracy_vs_interpretability_corrected.png")


def print_table7_latex(data, flagged):
    print("\n" + "=" * 70)
    print("Table 7 LaTeX (paste-ready)")
    print("=" * 70)
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"Method & \multicolumn{2}{c}{House A} & \multicolumn{2}{c}{House B} & Avg \\")
    print(r" & R1 & R2 & R1 & R2 & Acc. \\")
    print(r"\midrule")
    for m in MODEL_ORDER:
        vals = data[m]
        avg = np.mean(list(vals.values()))
        cells = []
        for key in ["A_R1", "A_R2", "B_R1", "B_R2"]:
            flag = "$^*$" if (m, key) in flagged else ""
            cells.append(f"{vals[key]:.2f}\\%{flag}")
        avg_flag = "$^*$" if any((m, k) in flagged for k in vals) else ""
        print(f"{m} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} & "
              f"{avg:.2f}\\%{avg_flag} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="figures")
    parser.add_argument("--from_csv", default=None,
                        help="Optional: load numbers from step10's CSV instead "
                             "of the hardcoded values in this script")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.from_csv:
        data, flagged = load_from_csv(args.from_csv)
        print(f"Loaded corrected values from {args.from_csv}")
    else:
        data, flagged = CORRECTED, FLAGGED_CELLS
        print("Using hardcoded corrected values (see script docstring for provenance)")

    print("\nGenerating figures...")
    fig1_comparative(data, flagged, args.out_dir)
    fig2_heatmap(data, flagged, args.out_dir)
    fig8_accuracy_vs_interpretability(data, flagged, args.out_dir)

    print_table7_latex(data, flagged)

    print(f"\nDone. Figures in {args.out_dir}/")
    print("\nNOTE: Figures 3-6 (ablation, lag-sensitivity, temporal CV, "
          "per-class F1) are NOT regenerated by this script -- they need "
          "fresh verification runs using the corrected 60-feature causal "
          "pipeline (paper_features.py), which haven't been done yet.")


if __name__ == "__main__":
    main()
