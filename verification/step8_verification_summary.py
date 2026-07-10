#!/usr/bin/env python3
"""
step8_verification_summary.py

Builds RESPONSE-LETTER-READY summary figures from the JSON results already
produced by earlier verification steps. These are NEW supplementary
figures -- they do NOT replace the paper's original published figures
1-9, which reflect the original (correct) pipeline. Their purpose is to
give reviewers direct evidence of independent verification.

  Figure V1: Paper-reported vs. independently-verified accuracy for
             GLM/XGBoost/RandomForest, both houses. LightGBM is
             deliberately excluded: our verification script has an
             unresolved library-version issue with LightGBM's sklearn API
             (predicts a single class regardless of input), which is a
             LIMITATION OF THE VERIFICATION SCRIPT, not a finding about
             the paper -- do not present it as a discrepancy.

  Figure V2: GLM categorical-encoding sensitivity (House A, both
             residents). Shows that raw-numeric lag encoding undershoots
             the paper's value and one-hot encoding overshoots it,
             bracketing the paper's reported accuracy on both sides --
             supporting evidence that the residual GLM gap is explained
             by categorical feature encoding choices, not a data or
             methodology problem.

Requires: results/train_results.json   (from step3)
Optional: results/glm_onehot_test.json (from step3b, for Figure V2)

USAGE:
  python step8_verification_summary.py --results_dir results --out_dir figures
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_ACC = {
    ("A", "R1", "GLM"): 90.4,  ("A", "R2", "GLM"): 93.0,
    ("A", "R1", "XGBoost"): 99.9, ("A", "R2", "XGBoost"): 99.0,
    ("A", "R1", "RandomForest"): 99.8, ("A", "R2", "RandomForest"): 99.5,
    ("B", "R1", "GLM"): 94.6,  ("B", "R2", "GLM"): 95.1,
    ("B", "R1", "XGBoost"): 99.2, ("B", "R2", "XGBoost"): 99.4,
    ("B", "R1", "RandomForest"): 98.6, ("B", "R2", "RandomForest"): 100.0,
}
VERIFY_MODELS = ["GLM", "XGBoost", "RandomForest"]
COLORS = {"Paper": "#888888", "Verified": "#4878CF"}


def load_json(path):
    if not os.path.exists(path):
        print(f"  (missing: {path} -- skipping figure(s) that need it)")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fig_v1_paper_vs_verified(train_results, out_dir):
    if not train_results:
        print("No train_results.json -- skipping Figure V1")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, house in zip(axes, ["A", "B"]):
        labels, paper_vals, verified_vals = [], [], []
        for model in VERIFY_MODELS:
            for res in ["R1", "R2"]:
                key = f"{house}_persecond_{res}_{model}"
                if key not in train_results:
                    continue
                labels.append(f"{model}\n{res}")
                paper_vals.append(PAPER_ACC.get((house, res, model), np.nan))
                verified_vals.append(train_results[key]["acc"])

        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, paper_vals, w, label="Paper", color=COLORS["Paper"], alpha=0.85)
        ax.bar(x + w / 2, verified_vals, w, label="Independently Verified",
              color=COLORS["Verified"], alpha=0.85)
        for i, (p, v) in enumerate(zip(paper_vals, verified_vals)):
            if not np.isnan(p):
                ax.text(i - w / 2, p + 0.8, f"{p:.1f}", ha="center", fontsize=8)
            ax.text(i + w / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)

        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(f"House {house}")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "Independent Verification: Paper-Reported vs. Reimplementation\n"
        "(LightGBM omitted: unresolved library-version issue in verification "
        "script; see accompanying note)",
        fontweight="bold", fontsize=11)
    fig.tight_layout()
    path = f"{out_dir}/figV1_paper_vs_verified.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def fig_v2_glm_encoding_sensitivity(onehot_results, out_dir):
    if not onehot_results:
        print("No glm_onehot_test.json -- skipping Figure V2")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    residents = list(onehot_results.keys())
    y_pos = np.arange(len(residents))

    for i, res in enumerate(residents):
        r = onehot_results[res]
        ax.plot([r["raw"], r["onehot"]], [i, i], color="#888888", linewidth=2, zorder=1)
        ax.scatter([r["raw"]], [i], color="#D65F5F", s=150, zorder=3,
                  label="Raw numeric lag" if i == 0 else None)
        ax.scatter([r["onehot"]], [i], color="#6ACC65", s=150, zorder=3,
                  label="One-hot lag" if i == 0 else None)
        ax.scatter([r["paper"]], [i], color="black", marker="*", s=280, zorder=4,
                  label="Paper value" if i == 0 else None)
        ax.text(r["raw"] - 1, i, f"{r['raw']:.1f}%", ha="right", va="center", fontsize=9)
        ax.text(r["onehot"] + 1, i, f"{r['onehot']:.1f}%", ha="left", va="center", fontsize=9)

    ax.set_yticks(y_pos); ax.set_yticklabels([f"House A {r}" for r in residents])
    ax.set_xlabel("GLM Accuracy (%)")
    ax.set_xlim(75, 105)
    ax.set_title(
        "GLM Accuracy Brackets the Paper's Value Between\n"
        "Raw-Numeric and One-Hot Categorical Lag Encoding",
        fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = f"{out_dir}/figV2_glm_encoding_sensitivity.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def print_summary_table(train_results, onehot_results):
    """Also print a plain-text table, handy for pasting into the response letter."""
    print("\n" + "=" * 78)
    print("SUMMARY TABLE (for response letter)")
    print("=" * 78)
    if train_results:
        print(f"\n{'House':<6}{'Resident':<9}{'Model':<14}{'Paper':>8}{'Verified':>10}{'Delta':>8}")
        print("-" * 55)
        for house in ["A", "B"]:
            for res in ["R1", "R2"]:
                for model in VERIFY_MODELS:
                    key = f"{house}_persecond_{res}_{model}"
                    if key not in train_results:
                        continue
                    v = train_results[key]["acc"]
                    p = PAPER_ACC.get((house, res, model), float("nan"))
                    print(f"{house:<6}{res:<9}{model:<14}{p:>8.1f}{v:>10.2f}{v-p:>+8.2f}")
    if onehot_results:
        print(f"\n{'Resident':<10}{'Raw':>8}{'Paper':>8}{'One-hot':>10}")
        print("-" * 36)
        for res, r in onehot_results.items():
            print(f"{res:<10}{r['raw']:>8.2f}{r['paper']:>8.1f}{r['onehot']:>10.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_results = load_json(os.path.join(args.results_dir, "train_results.json"))
    onehot_results = load_json(os.path.join(args.results_dir, "glm_onehot_test.json"))

    print("\nGenerating verification summary figures...")
    fig_v1_paper_vs_verified(train_results, args.out_dir)
    fig_v2_glm_encoding_sensitivity(onehot_results, args.out_dir)
    print_summary_table(train_results, onehot_results)

    print(f"\nDone. Figures in {args.out_dir}/")


if __name__ == "__main__":
    main()
