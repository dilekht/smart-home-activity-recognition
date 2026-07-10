#!/usr/bin/env python3
"""
regenerate_figs_3_4_5_6.py — Generates Figures 3 (ablation), 4 (lag
sensitivity), 5 (temporal CV), and 6 (per-class F1) from the JSON outputs
of step11-step14, using the corrected causal pipeline throughout.

USAGE:
  python regenerate_figs_3_4_5_6.py --results_dir results --out_dir figures
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    if not os.path.exists(path):
        print(f"  (missing: {path} -- skipping dependent figure)")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def fig3_ablation(ablation, out_dir):
    if not ablation:
        return
    order = ["Sensors Only", "No FP-Growth", "No Conflict Risk",
            "No Cross-Resident", "No Lag Features", "Full Model"]
    order = [o for o in order if o in ablation]
    full_acc = ablation["Full Model"]["mean_acc"]

    accs = [ablation[o]["mean_acc"] for o in order]
    stds = [ablation[o]["std_acc"] for o in order]
    deltas = [ablation[o]["delta"] for o in order]
    cis = [ablation[o].get("bootstrap_ci", [0, 0]) for o in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Ablation Study — Feature Group Contributions (GLM, Corrected Features)",
                fontweight="bold")

    colors = ["#4878CF" if o == "Full Model" else
             ("#D65F5F" if d < -0.1 else "#6ACC65") for o, d in zip(order, deltas)]
    ax1.barh(order, accs, xerr=stds, color=colors, alpha=0.85, capsize=4)
    ax1.axvline(full_acc, color="navy", linestyle="--", label=f"Full Model ({full_acc:.2f}%)")
    for i, (a, s) in enumerate(zip(accs, stds)):
        ax1.text(a + s + 0.5, i, f"{a:.2f}%", va="center", fontsize=9)
    ax1.set_xlabel("Average Accuracy (%)"); ax1.set_xlim(0, 105); ax1.legend()
    ax1.set_title("Absolute Accuracy (mean ± std across 4 splits)")

    ci_err = [[d - c[0] for d, c in zip(deltas, cis)],
             [c[1] - d for d, c in zip(deltas, cis)]]
    # guard against Full Model having no CI (delta=0)
    ci_err = [[max(0, v) for v in ci_err[0]], [max(0, v) for v in ci_err[1]]]
    ax2.barh(order, deltas, xerr=ci_err, color=colors, alpha=0.85, capsize=4)
    ax2.axvline(0, color="black", linewidth=0.8)
    for i, (d, lo_err, hi_err) in enumerate(zip(deltas, ci_err[0], ci_err[1])):
        # place label BEYOND the whisker cap, not just beyond the bar, so
        # the CI line doesn't render through the text
        whisker_extent = hi_err if d >= 0 else -lo_err
        label_x = d + whisker_extent + (0.4 if d >= 0 else -0.4)
        ax2.text(label_x, i, f"{d:+.2f}%", va="center",
                 ha="left" if d >= 0 else "right", fontsize=9)
    ax2.set_xlabel("Δ Accuracy vs Full Model (%), with 95% bootstrap CI")
    ax2.set_title("Change vs Full Model\n(day-block bootstrap, not per-second t-test)")
    # extra x-margin so labels beyond the widest whisker aren't clipped
    ax2.margins(x=0.15)

    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig3_ablation_corrected.png")


def fig4_lag_sensitivity(lag_sens, out_dir):
    if not lag_sens:
        return
    ks = sorted([int(k) for k in lag_sens.keys()])
    accs = [lag_sens[str(k)]["mean_acc"] for k in ks]
    labels = [f"{k}s" for k in ks]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(ks)), accs, "o-", color="#4878CF", linewidth=2, markersize=8)
    default_idx = ks.index(5) if 5 in ks else None
    if default_idx is not None:
        ax.axvline(default_idx, color="red", linestyle="--", label="Paper default (k=5)")
    for i, (l, v) in enumerate(zip(labels, accs)):
        ax.text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(labels)
    ax.set_xlabel("Lag Window Size k (seconds)")
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Lag Window Sensitivity Analysis (Corrected Features)", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.4)
    span = max(accs) - min(accs)
    ax.set_ylim(min(accs) - max(1, span), max(accs) + max(1, span))
    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig4_lag_sensitivity_corrected.png")


def fig5_temporal_cv(cv, out_dir):
    if not cv:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    labels, means, cis, colors = [], [], [], []
    color_map = {"A": "#4878CF", "B": "#E8824B"}
    for house in ["A", "B"]:
        for res in ["R1", "R2"]:
            key = f"{house}_{res}"
            if key in cv:
                labels.append(f"House {house}\n{res}")
                means.append(cv[key]["mean"])
                cis.append(cv[key]["ci95"])
                colors.append(color_map[house])

    x = np.arange(len(labels))
    ax.bar(x, means, color=colors, alpha=0.8)
    ax.errorbar(x, means, yerr=cis, fmt="none", color="black", capsize=5)
    for i, (m, c) in enumerate(zip(means, cis)):
        ax.text(i, m + c + 1.5, f"{m:.1f}%\n±{c:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_ylim(0, 118)  # extra headroom so labels clear the 2-line title below
    ax.set_title("Temporal Walk-Forward Cross-Validation (5 folds, Corrected Features)\n"
                "Error bars = 95% Confidence Interval", fontweight="bold", pad=14)
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig5_temporal_cv_corrected.png")


def fig6_per_class_f1(pcf1, out_dir):
    if not pcf1:
        return
    rows = pcf1["per_class"]  # already sorted rarest-first by the generating script
    names = [r["class_name"] for r in rows]
    f1s = [r["f1"] for r in rows]
    ns = [r["support"] for r in rows]
    colors = ["#D65F5F" if v < 0.5 else "#E8824B" if v < 0.8 else "#4878CF" for v in f1s]

    fig, ax = plt.subplots(figsize=(11, max(6, len(names) * 0.35)))
    ax.barh(range(len(names)), f1s, color=colors, alpha=0.85)
    for i, (f, n) in enumerate(zip(f1s, ns)):
        if f == 0:
            # zero-height bars are invisible -- add a small visible marker
            # so this isn't mistaken for missing data
            ax.scatter([0.008], [i], color="#D65F5F", s=40, zorder=5, marker="|")
        ax.text(max(f, 0.02) + 0.01, i, f"F1={f:.2f}  n={n}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0.8, color="grey", linestyle="--", alpha=0.6)
    ax.set_xlabel("F1-Score"); ax.set_xlim(0, 1.15)
    ax.set_title(f"Per-Class F1 Score — GLM, House A, Resident 1 (Corrected Features)\n"
                f"Overall accuracy: {pcf1['overall_acc']:.2f}%, "
                f"macro-F1: {pcf1['overall_macro_f1']:.3f}",
                fontweight="bold")
    fig.tight_layout()
    savefig(fig, f"{out_dir}/fig6_per_class_f1_corrected.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ablation = load_json(os.path.join(args.results_dir, "ablation_corrected.json"))
    lag_sens = load_json(os.path.join(args.results_dir, "lag_sensitivity_corrected.json"))
    cv = load_json(os.path.join(args.results_dir, "temporal_cv_corrected.json"))
    pcf1 = load_json(os.path.join(args.results_dir, "per_class_f1_corrected.json"))

    print("\nGenerating figures...")
    fig3_ablation(ablation, args.out_dir)
    fig4_lag_sensitivity(lag_sens, args.out_dir)
    fig5_temporal_cv(cv, args.out_dir)
    fig6_per_class_f1(pcf1, args.out_dir)

    print(f"\nDone. Figures in {args.out_dir}/")


if __name__ == "__main__":
    main()
