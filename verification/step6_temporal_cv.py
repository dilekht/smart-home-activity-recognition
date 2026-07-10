#!/usr/bin/env python3
"""
step6_temporal_cv.py — Run this SEVENTH. Takes 15-30 minutes (GLM, 5 folds x 2 houses x 2 residents).

5-fold temporal walk-forward cross-validation, matching the paper's Fig.5.
Each fold trains on an expanding window of early days and tests on the
next block of days (never trains on future data relative to its test set).

USAGE:
  python step6_temporal_cv.py --house_a data\\HouseA --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house, build_features, get_models, train_eval

PAPER_CV = {
    ("A", "R1"): (85.1, 6.6), ("A", "R2"): (85.4, 8.4),
    ("B", "R1"): (93.4, 4.4), ("B", "R2"): (93.5, 4.1),
}


def make_folds(data, n_folds=5):
    n_days = len(data) // 86400
    fold_size = n_days // (n_folds + 1)
    folds = []
    for i in range(1, n_folds + 1):
        train_end = fold_size * i * 86400
        test_end = min(train_end + fold_size * 86400, len(data))
        folds.append((data[:train_end], data[train_end:test_end]))
    return folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--n_folds", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results = {}

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        folds = make_folds(data, n_folds=args.n_folds)
        print(f"  {len(folds)} folds from {n_days} days")

        for res_label, res_col in [("R1", 20), ("R2", 21)]:
            accs = []
            for i, (train_raw, test_raw) in enumerate(folds):
                Xtr, r1tr, r2tr, _ = build_features(train_raw, mode="episode", lag_param=5, n_lag=5)
                Xte, r1te, r2te, _ = build_features(test_raw, mode="episode", lag_param=5, n_lag=5)
                ytr = r1tr if res_label == "R1" else r2tr
                yte = r1te if res_label == "R1" else r2te
                glm = get_models()["GLM"]
                r = train_eval(glm, Xtr, ytr, Xte, yte)
                accs.append(r["acc"])
                print(f"    Fold {i+1}: acc={r['acc']:.2f}%")

            mean_acc = float(np.mean(accs))
            ci95 = float(1.96 * np.std(accs) / np.sqrt(len(accs)))
            paper_mean, paper_ci = PAPER_CV.get((house, res_label), (None, None))
            print(f"  House {house} {res_label}: mean={mean_acc:.1f}% CI95=±{ci95:.1f}%  "
                  f"(paper: {paper_mean}% ±{paper_ci}%)" if paper_mean else "")
            results[f"{house}_{res_label}"] = {
                "fold_accs": accs, "mean": mean_acc, "ci95": ci95,
            }

    out_path = os.path.join(args.out_dir, "temporal_cv_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("Proceed to step7_generate_figures.py")


if __name__ == "__main__":
    main()
