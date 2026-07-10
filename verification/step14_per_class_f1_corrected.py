#!/usr/bin/env python3
"""
step14_per_class_f1_corrected.py — Rebuilds Figure 6 (per-class F1 for
GLM, House A, Resident 1) using the CORRECTED (causal) 60-feature
pipeline and the paper's exact GLM hyperparameters. Single fit (fast,
~10-15 minutes -- this is the same cost as one cell of step9's run).

USAGE:
  python step14_per_class_f1_corrected.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house, ACTIVITY_NAMES
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range, train_eval_glm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data, n_days = load_house(args.house_a)
    n_test = args.test_days * 86400
    train_raw, test_raw = data[:-n_test], data[-n_test:]

    print("Building corrected causal features (House A, R1)...")
    Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
    Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw)//86400)

    glm = get_paper_models()["GLM"]
    print("Training GLM...")
    r = train_eval_glm(glm, Xtr, r1tr, Xte, r1te)

    print(f"\nOverall accuracy: {r['acc']:.2f}%  macro-F1: {r['macro_f1']:.3f}\n")

    # class support (test-set counts) for sorting rarest-first, matching Fig.6
    test_counts = {int(c): int((r1te == c).sum()) for c in np.unique(r1te)}

    print(f"{'Class':<25}{'ID':>5}{'F1':>8}{'Support (n)':>14}")
    print("-" * 55)
    sorted_classes = sorted(r["per_class_f1"].keys(), key=lambda c: test_counts.get(c, 0))
    rows = []
    for c in sorted_classes:
        f1 = r["per_class_f1"][c]
        n = test_counts.get(c, 0)
        name = ACTIVITY_NAMES.get(c, f"code{c}")
        print(f"{name:<25}{c:>5}{f1:>8.3f}{n:>14}")
        rows.append({"class_id": c, "class_name": name, "f1": f1, "support": n})

    out_path = os.path.join(args.out_dir, "per_class_f1_corrected.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"overall_acc": r["acc"], "overall_macro_f1": r["macro_f1"],
                  "per_class": rows}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
