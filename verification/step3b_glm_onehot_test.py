#!/usr/bin/env python3
"""
step3b_glm_onehot_test.py — QUICK DIAGNOSTIC. Takes ~10-15 minutes (GLM only,
House A, both residents, persecond mode).

HYPOTHESIS (from step3 results): GLM underperforms XGBoost/RandomForest
in 'persecond' mode not because of episode-vs-persecond lag construction,
but because R1_lag_1..R1_lag_5 are fed as RAW NUMERIC activity codes
(1-27) rather than one-hot encoded categorical indicators. Since activity
codes are arbitrary labels with no linear ordering, a linear model (GLM)
cannot express "predict class = value of this feature" the way a tree
model trivially can via threshold splits. This would explain why trees
match the paper closely in persecond mode while GLM does not.

This script re-runs GLM on House A (both residents) in persecond mode,
comparing:
  (a) lag features as raw integers (what step3 already tested)
  (b) lag features one-hot encoded

If (b) closes most of the gap to the paper's 90.4%/93.0%, this confirms
the hypothesis and explains the discrepancy cleanly -- no code/data issue,
just a modeling choice difference between our verification GLM and the
original pipeline's likely categorical encoding.

USAGE:
  python step3b_glm_onehot_test.py --cache_dir cache --out_dir results
"""
import argparse
import json
import os
import numpy as np
from sklearn.preprocessing import OneHotEncoder

from common import get_models, train_eval

PAPER_GLM = {"R1": 90.4, "R2": 93.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.cache_dir, "houseA_persecond.npz")
    if not os.path.exists(cache_path):
        print(f"ERROR: {cache_path} not found. Run step2 first.")
        return

    d = np.load(cache_path, allow_pickle=True)
    X, r1, r2 = d["X"], d["r1"], d["r2"]
    names = list(d["names"])
    n_test = args.test_days * 86400
    Xtr_full, Xte_full = X[:-n_test], X[-n_test:]

    lag_idx = [i for i, n in enumerate(names) if n.startswith("R1_lag_") or n.startswith("R2_lag_")]
    other_idx = [i for i in range(len(names)) if i not in lag_idx]
    print(f"Lag columns (will be one-hot encoded): {[names[i] for i in lag_idx]}")
    print(f"Other columns (unchanged): {len(other_idx)}\n")

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xtr_lag_oh = enc.fit_transform(Xtr_full[:, lag_idx])
    Xte_lag_oh = enc.transform(Xte_full[:, lag_idx])
    print(f"One-hot expanded lag block: {Xtr_lag_oh.shape[1]} columns "
          f"(from {len(lag_idx)} raw columns)\n")

    Xtr_oh = np.hstack([Xtr_full[:, other_idx], Xtr_lag_oh]).astype(np.float32)
    Xte_oh = np.hstack([Xte_full[:, other_idx], Xte_lag_oh]).astype(np.float32)

    results = {}
    for res_label, ycol in [("R1", r1), ("R2", r2)]:
        ytr, yte = ycol[:-n_test], ycol[-n_test:]
        glm = get_models()["GLM"]

        print(f"--- Resident {res_label} ---")
        r_raw = train_eval(glm, Xtr_full, ytr, Xte_full, yte)
        print(f"  Raw numeric lag:  acc={r_raw['acc']:.2f}%  "
              f"(paper={PAPER_GLM[res_label]}%, delta={r_raw['acc']-PAPER_GLM[res_label]:+.2f})  "
              f"train={r_raw['train_time']:.0f}s")

        r_oh = train_eval(glm, Xtr_oh, ytr, Xte_oh, yte)
        print(f"  One-hot lag:      acc={r_oh['acc']:.2f}%  "
              f"(paper={PAPER_GLM[res_label]}%, delta={r_oh['acc']-PAPER_GLM[res_label]:+.2f})  "
              f"train={r_oh['train_time']:.0f}s\n")

        results[res_label] = {"raw": r_raw["acc"], "onehot": r_oh["acc"],
                              "paper": PAPER_GLM[res_label]}

    out_path = os.path.join(args.out_dir, "glm_onehot_test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    for res, r in results.items():
        improvement = r["onehot"] - r["raw"]
        remaining_gap = r["onehot"] - r["paper"]
        print(f"  {res}: one-hot improved accuracy by {improvement:+.2f}pp "
              f"(remaining gap to paper: {remaining_gap:+.2f}pp)")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
