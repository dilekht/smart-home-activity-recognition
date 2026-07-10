#!/usr/bin/env python3
"""
step20_glm_coefficients.py — Extracts real GLM coefficients on the
corrected causal pipeline, to substantiate the paper's "full
interpretability" claim (Section 6.1), which a reviewer correctly noted
was never actually backed by a shown coefficient analysis anywhere in the
original results.

For House A, Resident 1 (matching Figure 6's per-class analysis), fits
the exact paper GLM (StandardScaler + class_weight='balanced' + lbfgs)
and reports, for a handful of representative activities, the top-8
features by absolute standardized coefficient magnitude (sign included).

USAGE:
  python step20_glm_coefficients.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder

from common import load_house, ACTIVITY_NAMES
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range

# A handful of activities with clear, interpretable stories worth reporting
FOCUS_ACTIVITIES = [11, 12, 14, 2]  # Sleeping, Watching TV, Having Shower, Going Out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data, n_days = load_house(args.house_a)
    n_test = args.test_days * 86400
    train_raw, test_raw = data[:-n_test], data[-n_test:]

    print("Building corrected causal features (House A, R1)...")
    Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)

    glm = get_paper_models()["GLM"]
    from sklearn.base import clone
    model = clone(glm)

    enc = LabelEncoder()
    enc.fit(np.unique(r1tr))
    yt_enc = enc.transform(r1tr).astype(np.int32)

    print("Fitting GLM (this is the same model used for Table 7 / Figure 6)...")
    model.fit(Xtr, yt_enc)

    # model is a Pipeline(StandardScaler, LogisticRegression) -- get the
    # classifier step's coefficients (already in standardized-feature space,
    # since they're fit AFTER the StandardScaler step)
    clf = model.named_steps["clf"]
    coefs = clf.coef_  # shape (n_classes, n_features) for multinomial lbfgs
    classes = enc.classes_  # original activity IDs, in the same order as coefs' rows

    print(f"\nCoefficient matrix shape: {coefs.shape} "
          f"({len(classes)} classes x {len(names)} features)\n")

    results = {}
    for act_id in FOCUS_ACTIVITIES:
        if act_id not in classes:
            print(f"  Activity {act_id} not in training classes, skipping")
            continue
        row_idx = list(classes).index(act_id)
        row = coefs[row_idx]
        order = np.argsort(-np.abs(row))[:args.top_k]

        act_name = ACTIVITY_NAMES.get(act_id, f"ID{act_id}")
        print(f"--- {act_name} (class {act_id}) ---")
        top_features = []
        for idx in order:
            print(f"    {names[idx]:<25} {row[idx]:+.3f}")
            top_features.append({"feature": names[idx], "coefficient": float(row[idx])})
        results[act_name] = top_features
        print()

    out_path = os.path.join(args.out_dir, "glm_coefficients.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
