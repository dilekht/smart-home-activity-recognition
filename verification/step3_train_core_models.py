#!/usr/bin/env python3
"""
step3_train_core_models.py — Run this FOURTH. Takes 15-40 minutes
(GLM is the slow one; XGBoost/RF/LightGBM are fast).

Loads the cached feature matrices from step2, does the paper's temporal
split (last 8 days = test), and trains all available models for both
residents x both houses x both lag modes ('persecond' and 'episode').

Saves results to results/train_results.json and prints a comparison
table against the paper's published values for BOTH lag modes, so you
can see empirically which mode reproduces the paper's numbers.

USAGE:
  python step3_train_core_models.py --cache_dir cache --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import get_models, train_eval, ACTIVITY_NAMES

# Paper's published accuracy values, read directly from the submitted figures
PAPER_ACC = {
    ("A", "R1", "GLM"): 90.4,  ("A", "R2", "GLM"): 93.0,
    ("A", "R1", "XGBoost"): 99.9, ("A", "R2", "XGBoost"): 99.0,
    ("A", "R1", "LightGBM"): 98.6, ("A", "R2", "LightGBM"): 99.0,
    ("A", "R1", "RandomForest"): 99.8, ("A", "R2", "RandomForest"): 99.5,
    ("B", "R1", "GLM"): 94.6,  ("B", "R2", "GLM"): 95.1,
    ("B", "R1", "XGBoost"): 99.2, ("B", "R2", "XGBoost"): 99.4,
    ("B", "R1", "LightGBM"): 99.3, ("B", "R2", "LightGBM"): 98.8,
    ("B", "R1", "RandomForest"): 98.6, ("B", "R2", "RandomForest"): 100.0,
}


def temporal_split_arrays(X, r1, r2, test_days=8, n_days=30):
    """Split pre-built feature arrays by the last `test_days` days."""
    n_test = test_days * 86400
    return (X[:-n_test], r1[:-n_test], r2[:-n_test],
            X[-n_test:], r1[-n_test:], r2[-n_test:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}

    for house in ["A", "B"]:
        for mode in ["persecond", "episode"]:
            cache_path = os.path.join(args.cache_dir, f"house{house}_{mode}.npz")
            if not os.path.exists(cache_path):
                print(f"SKIP: {cache_path} not found (run step2 first)")
                continue

            print(f"\n{'='*60}\nHouse {house} | mode={mode}\n{'='*60}")
            d = np.load(cache_path, allow_pickle=True)
            X, r1, r2 = d["X"], d["r1"], d["r2"]
            n_days = int(d["n_days"])

            Xtr, r1tr, r2tr, Xte, r1te, r2te = temporal_split_arrays(
                X, r1, r2, test_days=args.test_days, n_days=n_days)
            print(f"  Train rows: {len(Xtr):,}  Test rows: {len(Xte):,}")

            for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
                print(f"\n  Resident {res_label}")
                for model_name, model in get_models().items():
                    r = train_eval(model, Xtr, ytr, Xte, yte)
                    paper_val = PAPER_ACC.get((house, res_label, model_name))
                    diff_str = ""
                    if paper_val is not None:
                        delta = r["acc"] - paper_val
                        diff_str = f"  (paper={paper_val:.1f}%, delta={delta:+.2f})"
                    print(f"    [{model_name:<13}] acc={r['acc']:.2f}%  "
                          f"macro_f1={r['macro_f1']:.3f}  "
                          f"train={r['train_time']:.0f}s{diff_str}")
                    all_results[f"{house}_{mode}_{res_label}_{model_name}"] = r

    out_path = os.path.join(args.out_dir, "train_results.json")
    # per_class_f1 dict keys are ints -> convert to str for JSON
    json_safe = {}
    for k, v in all_results.items():
        v2 = dict(v)
        v2["per_class_f1"] = {str(kk): vv for kk, vv in v["per_class_f1"].items()}
        json_safe[k] = v2
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(json_safe, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Saved results to {out_path}")
    print("Compare the two modes' 'delta' columns above -- whichever mode")
    print("gets closer to the paper values (especially for GLM) is the")
    print("more likely match for the original feature engineering.")
    print("Proceed to step4_ablation.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
