#!/usr/bin/env python3
"""
step22_lightgbm_stability_search.py — Systematic search for a LightGBM
configuration that is BOTH accurate and stable across seeds for House A
Resident 1 (the one split where the paper's documented hyperparameters
show 1/7 seeds converging). Tests several targeted alternatives, each
across the same 7 seeds used in earlier diagnostics, so results are
directly comparable to the originally reported numbers.

Variants tested:
  baseline   : the paper's exact config (300 trees, depth 15, 127 leaves,
               class_weight='balanced', min_child_samples=5) -- known
               unstable (1/7 seeds succeed)
  no_maxdepth: same but max_depth=-1 (unconstrained, leaf-wise only)
  smaller    : fewer leaves (31, LightGBM's own default) with
               max_depth=-1, class_weight still 'balanced'
  subsample  : baseline + feature_fraction=0.8 + bagging_fraction=0.8 +
               bagging_freq=1 (randomized subsampling per tree, a
               standard stabilization technique for unstable GBM training)
  slow_lr    : baseline but learning_rate=0.02 with n_estimators=750
               (slower, smoother convergence)
  extra_trees: baseline + extra_trees=True (randomized split thresholds,
               reduces variance at some cost to per-tree fit quality)

USAGE:
  python step22_lightgbm_stability_search.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house
from paper_eval_common import build_features_for_range

SEEDS = [42, 0, 1, 7, 123, 55, 99]

VARIANTS = {
    "baseline": dict(n_estimators=300, max_depth=15, num_leaves=127,
                     learning_rate=0.05, class_weight="balanced",
                     min_child_samples=5),
    "no_maxdepth": dict(n_estimators=300, max_depth=-1, num_leaves=127,
                        learning_rate=0.05, class_weight="balanced",
                        min_child_samples=5),
    "smaller_leaves": dict(n_estimators=300, max_depth=-1, num_leaves=31,
                           learning_rate=0.05, class_weight="balanced",
                           min_child_samples=5),
    "subsample": dict(n_estimators=300, max_depth=15, num_leaves=127,
                      learning_rate=0.05, class_weight="balanced",
                      min_child_samples=5, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1),
    "slow_lr": dict(n_estimators=750, max_depth=15, num_leaves=127,
                    learning_rate=0.02, class_weight="balanced",
                    min_child_samples=5),
    "extra_trees": dict(n_estimators=300, max_depth=15, num_leaves=127,
                        learning_rate=0.05, class_weight="balanced",
                        min_child_samples=5, extra_trees=True),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import lightgbm as lgb
    from sklearn.preprocessing import LabelEncoder

    data, n_days = load_house(args.house_a)
    n_test = args.test_days * 86400
    train_raw, test_raw = data[:-n_test], data[-n_test:]

    print("Building causal features (House A, R1)...")
    Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
    Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

    enc = LabelEncoder()
    enc.fit(np.unique(r1tr))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(r1tr).astype(np.int32)
    known_mask = np.isin(r1te, enc.classes_)
    yv_enc = enc.transform(r1te[known_mask]).astype(np.int32)

    results = {}
    for variant_name, kwargs in VARIANTS.items():
        print(f"\n{'='*60}\nVariant: {variant_name}\n{'='*60}")
        accs = []
        for seed in SEEDS:
            params = dict(kwargs)
            params["n_jobs"] = -1
            params["random_state"] = seed
            params["verbose"] = -1
            params["objective"] = "multiclass"
            params["num_class"] = n_classes
            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, yt_enc)
            pred = model.predict(Xte)
            pred = np.clip(np.round(pred).astype(np.int32), 0, n_classes - 1)
            acc = np.mean(pred[known_mask] == yv_enc) * 100
            accs.append(acc)
            print(f"    seed={seed:<4} acc={acc:6.2f}%")

        mean_acc, std_acc = np.mean(accs), np.std(accs)
        print(f"  -> mean={mean_acc:.2f}%  std={std_acc:.2f}%  "
              f"min={min(accs):.2f}%  max={max(accs):.2f}%")
        results[variant_name] = {"accs": accs, "mean": mean_acc, "std": std_acc,
                                 "config": kwargs}

    out_path = os.path.join(args.out_dir, "lightgbm_stability_search.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY (looking for high mean AND low std)\n{'='*70}")
    for name, r in results.items():
        stable = "STABLE" if r["std"] < 5 and r["mean"] > 90 else ""
        print(f"  {name:<16} mean={r['mean']:6.2f}%  std={r['std']:6.2f}%  {stable}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
