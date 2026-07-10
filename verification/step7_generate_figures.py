#!/usr/bin/env python3
"""
step7_generate_figures.py — Run this LAST. Takes a few seconds.

Loads all the JSON result files produced by steps 3, 4, and 6, and
regenerates figures 1, 2, 3, 5, 8, 9 (the ones that depend on trained
model results). Figures 4, 6, 7 are handled separately since they need
extra data not summarized in the main JSON files (fig4 -> step5's own
JSON; fig6 needs per-class F1 which IS in train_results.json; fig7 is
purely deterministic, no data needed).

USAGE:
  python step7_generate_figures.py --results_dir results --out_dir figures
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from common import ACTIVITY_NAMES

MODEL_ORDER = ["GLM", "XGBoost", "LightGBM", "RandomForest"]
COLORS = {"GLM": "#4878CF", "XGBoost": "#E8824B", "LightGBM": "#6ACC65", "RandomForest": "#D65F5F"}


def load_json(path):
    if not os.path.exists(path):
        print(f"  (missing: {path} -- skipping figures that need it)")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def get_models_present(train_results, mode):
    present = []
    for m in MODEL_ORDER:
        if any(f"{mode}_R1_{m}" in k or f"{mode}_R2_{m}" in k for k in train_results):
            present.append(m)
    return present


def fig1_2_comparative(train_results, mode, out_dir):
    models = get_models_present(train_results, mode)
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Comparative ML Results - ARAS Dataset (mode={mode})", fontweight="bold")
    for ax, house in zip(axes, ["A", "B"]):
        x = np.arange(len(models))
        w = 0.35
        for i, res in enumerate(["R1", "R2"]):
            accs = []
            for m in models:
                key = f"{house}_{mode}_{res}_{m}"
                accs.append(train_results.get(key, {}).get("acc", 0))
            bars = ax.bar(x + i * w - w / 2, accs, w, label=f"Resident {i+1}",
                          color=[COLORS[m] for m in models],
                          hatch="" if i == 0 else "////", alpha=0.85)
            for bar, v in zip(bars, accs):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.1f}",
                       ha="center", va="bottom", fontsize=8)
        ax.set_title(f"House {house}"); ax.set_xticks(x); ax.set_xticklabels(models)
        ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 101)
        ax.legend(); ax.grid(axis="y", alpha=0.4)
    savefig(fig, f"{out_dir}/fig1_comparative_{mode}.png")

    # Heatmap version
    data_mat = []
    for m in models:
        row = [train_results.get(f"{h}_{mode}_{r}_{m}", {}).get("acc", np.nan)
               for h in ["A", "B"] for r in ["R1", "R2"]]
        data_mat.append(row)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    im = ax2.imshow(data_mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(4)); ax2.set_xticklabels(["A-r1", "A-r2", "B-r1", "B-r2"])
    ax2.set_yticks(range(len(models))); ax2.set_yticklabels(models)
    for i in range(len(models)):
        for j in range(4):
            v = data_mat[i][j]
            if not np.isnan(v):
                ax2.text(j, i, f"{v:.1f}", ha="center", va="center")
    plt.colorbar(im, ax=ax2, label="Accuracy (%)")
    ax2.set_title(f"Performance Heatmap (mode={mode})", fontweight="bold")
    savefig(fig2, f"{out_dir}/fig2_heatmap_{mode}.png")


def fig3_ablation(ablation_results, out_dir):
    if not ablation_results:
        return
    order = [k for k in ["Sensors Only", "No Cross-Resident", "No Lag Features", "Full Model"]
             if k in ablation_results]
    full = ablation_results["Full Model"]["acc"]
    accs = [ablation_results[k]["acc"] for k in order]
    deltas = [a - full for a in accs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Ablation Study (GLM, House A, R1)", fontweight="bold")
    colors = ["#4878CF" if k == "Full Model" else ("#D65F5F" if d < -0.1 else "#6ACC65")
              for k, d in zip(order, deltas)]
    ax1.barh(order, accs, color=colors, alpha=0.85)
    ax1.axvline(full, color="navy", linestyle="--", label=f"Full ({full:.2f}%)")
    for i, v in enumerate(accs):
        ax1.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=9)
    ax1.set_xlabel("Accuracy (%)"); ax1.legend()

    ax2.barh(order, deltas, color=colors, alpha=0.85)
    ax2.axvline(0, color="black", linewidth=0.8)
    for i, v in enumerate(deltas):
        ax2.text(v + (0.2 if v >= 0 else -0.2), i, f"{v:+.2f}%", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9)
    ax2.set_xlabel("Delta vs Full Model (%)")
    savefig(fig, f"{out_dir}/fig3_ablation.png")


def fig5_temporal_cv(cv_results, out_dir):
    if not cv_results:
        return
    labels, means, cis = [], [], []
    for house in ["A", "B"]:
        for res in ["R1", "R2"]:
            key = f"{house}_{res}"
            if key in cv_results:
                labels.append(f"House {house}\n{res}")
                means.append(cv_results[key]["mean"])
                cis.append(cv_results[key]["ci95"])
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(labels))
    colors = ["#4878CF", "#4878CF", "#E8824B", "#E8824B"][:len(labels)]
    ax.bar(x, means, color=colors, alpha=0.8)
    ax.errorbar(x, means, yerr=cis, fmt="none", color="black", capsize=5)
    for i, (m, c) in enumerate(zip(means, cis)):
        ax.text(i, m + c + 0.5, f"{m:.1f}%\n±{c:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("Temporal Walk-Forward CV (5 folds)", fontweight="bold")
    savefig(fig, f"{out_dir}/fig5_temporal_cv.png")


def fig6_per_class_f1(train_results, mode, out_dir):
    key = f"A_{mode}_R1_GLM"
    if key not in train_results:
        return
    pcf1 = train_results[key]["per_class_f1"]
    if not pcf1:
        return
    items = sorted(pcf1.items(), key=lambda x: float(x[1]))
    names = [ACTIVITY_NAMES.get(int(c), f"ID{c}") for c, _ in items]
    f1s = [float(v) for _, v in items]
    colors = ["#D65F5F" if v < 0.5 else "#E8824B" if v < 0.8 else "#4878CF" for v in f1s]

    fig, ax = plt.subplots(figsize=(11, max(5, len(names) * 0.3)))
    ax.barh(range(len(names)), f1s, color=colors, alpha=0.85)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    for i, v in enumerate(f1s):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7)
    ax.set_xlabel("F1-Score"); ax.set_xlim(0, 1.05)
    ax.set_title(f"Per-Class F1 (GLM, House A, R1, mode={mode})", fontweight="bold")
    savefig(fig, f"{out_dir}/fig6_per_class_f1_{mode}.png")


def fig9_accuracy_vs_interpretability(train_results, mode, out_dir):
    models = get_models_present(train_results, mode)
    if not models:
        return
    interp = {"GLM": 4, "LightGBM": 2, "XGBoost": 2, "RandomForest": 1}
    fig, ax = plt.subplots(figsize=(7, 6))
    for m in models:
        accs = [train_results.get(f"{h}_{mode}_{r}_{m}", {}).get("acc")
                for h in ["A", "B"] for r in ["R1", "R2"]]
        accs = [a for a in accs if a is not None]
        if not accs:
            continue
        avg = np.mean(accs)
        ax.scatter(interp[m], avg, s=250, color=COLORS[m], label=m, zorder=5)
        ax.text(interp[m] + 0.05, avg, f"{m}\n{avg:.1f}%", fontsize=9)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["Opaque", "Low", "Medium", "Full"])
    ax.set_xlabel("Interpretability"); ax.set_ylabel("Avg Accuracy (%)")
    ax.set_title("Accuracy vs Interpretability", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.4)
    savefig(fig, f"{out_dir}/fig9_accuracy_vs_interpretability_{mode}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_results = load_json(os.path.join(args.results_dir, "train_results.json")) or {}
    ablation_results = load_json(os.path.join(args.results_dir, "ablation_results.json"))
    cv_results = load_json(os.path.join(args.results_dir, "temporal_cv_results.json"))

    print("\nGenerating figures...")
    for mode in ["persecond", "episode"]:
        fig1_2_comparative(train_results, mode, args.out_dir)
        fig6_per_class_f1(train_results, mode, args.out_dir)
        fig9_accuracy_vs_interpretability(train_results, mode, args.out_dir)
    fig3_ablation(ablation_results, args.out_dir)
    fig5_temporal_cv(cv_results, args.out_dir)

    print(f"\nDone. Figures saved to {args.out_dir}/")
    print("(fig4 lag-sensitivity plot: see results/lag_sensitivity_results.json from step5)")
    print("(fig7 conflict matrix: deterministic, doesn't need data -- reuse the original)")


if __name__ == "__main__":
    main()
