#!/usr/bin/env python3
"""
step12_lag_sensitivity_corrected.py — Rebuilds Table 10 and Figure 4
using the CORRECTED (causal) feature pipeline. Sweeps k in {1,5,30,60,300},
averaged across all 4 house/resident combinations, matching the paper's
methodology. Feature counts at each k match the paper exactly (52, 60,
110, 170, 650) by construction (paper_features.build_features_60's lag_k
parameter).

USAGE:
  python step12_lag_sensitivity_corrected.py --house_a data\\HouseA \\
      --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range, train_eval_glm

K_VALUES = [1, 5, 30, 60, 300]
PAPER_TABLE10 = {1: 93.36, 5: 93.27, 30: 93.54, 60: 93.35, 300: 93.28}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    glm_template = get_paper_models()["GLM"]
    results = {k: [] for k in K_VALUES}  # k -> list of 4 accuracies

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        for res_label, res_idx in [("R1", 20), ("R2", 21)]:
            print(f"\n  Resident {res_label}")
            for k in K_VALUES:
                Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0, lag_k=k)
                Xte, r1te, r2te, _ = build_features_for_range(
                    test_raw, len(train_raw)//86400, lag_k=k)
                ytr = r1tr if res_label == "R1" else r2tr
                yte = r1te if res_label == "R1" else r2te

                r = train_eval_glm(glm_template, Xtr, ytr, Xte, yte)
                print(f"    k={k:<4} acc={r['acc']:.2f}%  n_features={Xtr.shape[1]}")
                results[k].append(r["acc"])

    print(f"\n{'='*70}\nTABLE 10: Lag window sensitivity (mean across 4 combos)\n{'='*70}")
    print(f"{'k (seconds)':<15}{'Avg Accuracy':>15}{'Features':>12}{'Paper':>10}{'Delta':>10}")
    summary = {}
    for k in K_VALUES:
        mean_acc = np.mean(results[k])
        n_features = 50 + 2 * k
        paper_v = PAPER_TABLE10[k]
        delta = mean_acc - paper_v
        print(f"{k:<15}{mean_acc:>14.2f}%{n_features:>12}{paper_v:>10.2f}{delta:>+10.2f}")
        summary[k] = {"mean_acc": mean_acc, "n_features": n_features,
                      "paper": paper_v, "per_combo_accs": results[k]}

    accs = [summary[k]["mean_acc"] for k in K_VALUES]
    print(f"\nTotal range across all k: {max(accs) - min(accs):.2f}pp "
          f"(paper reports 0.27pp)")

    out_path = os.path.join(args.out_dir, "lag_sensitivity_corrected.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
