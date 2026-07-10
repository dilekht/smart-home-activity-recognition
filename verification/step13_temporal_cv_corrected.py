#!/usr/bin/env python3
"""
step13_temporal_cv_corrected.py — Rebuilds Table 11 and Figure 5 using the
CORRECTED (causal) 60-feature pipeline. 5-fold expanding-window
walk-forward CV, matching Section 4.4's description exactly: fold i
trains on the first 5*i days and tests on the NEXT 5 days (non-overlapping
test blocks, training set expands 5->10->15->20->25 days).

USAGE:
  python step13_temporal_cv_corrected.py --house_a data\\HouseA \\
      --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
import numpy as np
from scipy import stats

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range, train_eval_glm

PAPER_TABLE11 = {
    ("A", "R1"): (85.15, 6.56), ("A", "R2"): (85.45, 8.37),
    ("B", "R1"): (93.42, 4.37), ("B", "R2"): (93.53, 4.13),
}


def make_folds(data, n_folds=5, fold_size_days=5):
    """Fold i: train on days [0, fold_size*i), test on days
    [fold_size*i, fold_size*(i+1)) -- non-overlapping, expanding train set."""
    fold_size = fold_size_days * 86400
    folds = []
    for i in range(1, n_folds + 1):
        train_end = fold_size * i
        test_end = min(train_end + fold_size, len(data))
        if train_end >= len(data):
            break
        folds.append((data[:train_end], data[train_end:test_end], i))
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--n_folds", type=int, default=5)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    glm_template = get_paper_models()["GLM"]
    results = {}

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        folds = make_folds(data, n_folds=args.n_folds)
        print(f"  {len(folds)} folds from {n_days} days")

        for res_label, res_idx in [("R1", 20), ("R2", 21)]:
            print(f"\n  Resident {res_label}")
            fold_accs = []
            for train_raw, test_raw, fold_num in folds:
                Xtr, r1tr, r2tr, _ = build_features_for_range(train_raw, 0)
                Xte, r1te, r2te, _ = build_features_for_range(
                    test_raw, len(train_raw)//86400)
                ytr = r1tr if res_label == "R1" else r2tr
                yte = r1te if res_label == "R1" else r2te

                r = train_eval_glm(glm_template, Xtr, ytr, Xte, yte)
                print(f"    Fold {fold_num} (train={len(train_raw)//86400}d, "
                      f"test={len(test_raw)//86400}d): acc={r['acc']:.2f}%")
                fold_accs.append(r["acc"])

            mean_acc = float(np.mean(fold_accs))
            std_acc = float(np.std(fold_accs))
            ci95 = float(stats.t.ppf(0.975, len(fold_accs) - 1) * std_acc / np.sqrt(len(fold_accs)))
            paper_mean, paper_std = PAPER_TABLE11.get((house, res_label), (None, None))
            print(f"  -> mean={mean_acc:.2f}% std={std_acc:.2f}% CI95=+/-{ci95:.2f}%  "
                  f"(paper: {paper_mean}% +/-{paper_std}%)")

            results[f"{house}_{res_label}"] = {
                "fold_accs": fold_accs, "mean": mean_acc, "std": std_acc,
                "ci95": ci95, "paper_mean": paper_mean, "paper_std": paper_std,
            }

    out_path = os.path.join(args.out_dir, "temporal_cv_corrected.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
