#!/usr/bin/env python3
"""
step4_ablation.py — Run this FIFTH. Takes a few minutes (GLM only).

Ablation study on GLM, House A, Resident 1, using the cached 'episode'
feature matrix. Feature groups are selected BY NAME (not column index),
which avoids the index-drift bugs from earlier scripts.

Groups ablated:
  - Full Model            (all features)
  - No Lag Features        (drop R1_lag_*, R2_lag_*)
  - No Cross-Resident      (drop R2_lag_*, BothHome/OneAway/IsSynchronised)
  - Sensors Only           (keep only sensor_* columns)

NOTE: "No Conflict Risk" and "No FP-Growth" from the paper's original
ablation refer to feature groups from the recommender's downstream
pipeline (pattern-mining / conflict-risk indicators) that are NOT part
of this verification's core feature set, since we don't have the
original feature-engineering code. These two rows are OMITTED here
rather than faked -- if you have those feature definitions, they can
be added as additional named groups.

USAGE:
  python step4_ablation.py --cache_dir cache --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import get_models, train_eval


def cols_matching(names, prefixes):
    return [i for i, n in enumerate(names) if any(n.startswith(p) for p in prefixes)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.cache_dir, "houseA_episode.npz")
    if not os.path.exists(cache_path):
        print(f"ERROR: {cache_path} not found. Run step2 first.")
        return

    d = np.load(cache_path, allow_pickle=True)
    X, r1 = d["X"], d["r1"]
    names = list(d["names"])
    n_test = args.test_days * 86400
    Xtr, ytr = X[:-n_test], r1[:-n_test]
    Xte, yte = X[-n_test:], r1[-n_test:]

    print(f"Train rows: {len(Xtr):,}  Test rows: {len(Xte):,}")
    print(f"Total features: {len(names)}\n")

    groups = {
        "Full Model": [],
        "No Lag Features": ["R1_lag_", "R2_lag_"],
        "No Cross-Resident": ["R2_lag_", "BothHome", "OneAway", "IsSynchronised"],
        "Sensors Only": None,  # special-cased below: keep ONLY sensor_* cols
    }

    glm_template = get_models()["GLM"]
    results = {}

    for group_name, drop_prefixes in groups.items():
        if group_name == "Sensors Only":
            keep = [i for i, n in enumerate(names) if n.startswith("sensor_")]
        elif not drop_prefixes:
            keep = list(range(len(names)))
        else:
            drop = set(cols_matching(names, drop_prefixes))
            keep = [i for i in range(len(names)) if i not in drop]

        r = train_eval(glm_template, Xtr[:, keep], ytr, Xte[:, keep], yte)
        dropped_names = [names[i] for i in range(len(names)) if i not in keep]
        print(f"  {group_name:<20} acc={r['acc']:.2f}%  "
              f"(kept {len(keep)}/{len(names)} features)")
        results[group_name] = {**r, "n_features_kept": len(keep),
                                "dropped_features": dropped_names}

    full_acc = results["Full Model"]["acc"]
    print(f"\n{'Group':<20} {'Acc%':>8} {'Delta':>8}")
    print("-" * 40)
    for name, r in results.items():
        delta = r["acc"] - full_acc
        print(f"{name:<20} {r['acc']:>8.2f} {delta:>+8.2f}")

    out_path = os.path.join(args.out_dir, "ablation_results.json")
    json_safe = {k: {kk: (vv if kk != "per_class_f1"
                           else {str(a): b for a, b in vv.items()})
                      for kk, vv in v.items()}
                 for k, v in results.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(json_safe, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("Proceed to step5_lag_sensitivity.py")


if __name__ == "__main__":
    main()
