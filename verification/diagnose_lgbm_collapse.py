#!/usr/bin/env python3
"""
diagnose_lgbm_collapse.py — Targeted diagnostic for the LightGBM House A R1
collapse (99.53% -> 2.54%) seen ONLY in causal/forward mode, ONLY for that
one house/resident combo. Since XGBoost barely moved on the same data
(99.87% -> 99.37%), this is very unlikely to be a genuine finding about
the causal features -- more likely LightGBM-specific training instability
(the "prediction collapse" failure mode the paper's own Section 3.4.3
describes for insufficient-capacity configs; here we test whether it's a
similar collapse despite using the paper's stated fix).

Checks:
  1. What is LightGBM actually predicting? (all one class = literal
     collapse, matching the paper's own documented failure signature)
  2. Is this reproducible across different random seeds, or a fluke tied
     to seed=42 specifically?

USAGE:
  python diagnose_lgbm_collapse.py --house_a data\\HouseA --out_dir results
"""
import argparse
import os
import numpy as np
from collections import Counter

from common import load_house
from paper_features import build_features_60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    import lightgbm as lgb
    from sklearn.preprocessing import LabelEncoder

    data, n_days = load_house(args.house_a)
    n_test = args.test_days * 86400
    train_raw, test_raw = data[:-n_test], data[-n_test:]

    print("Building causal/forward features (House A, R1)...")
    Xtr, r1tr, r2tr, names = build_features_60(
        train_raw, leak_mode="causal", fill_mode="forward", day_offset=0)
    Xte, r1te, r2te, _ = build_features_60(
        test_raw, leak_mode="causal", fill_mode="forward",
        day_offset=len(train_raw) // 86400)

    enc = LabelEncoder()
    enc.fit(np.unique(r1tr))
    yt_enc = enc.transform(r1tr).astype(np.int32)
    known_mask = np.isin(r1te, enc.classes_)
    yv_enc = enc.transform(r1te[known_mask]).astype(np.int32)
    n_classes = len(enc.classes_)

    print(f"\nTrain class distribution (top 5 rarest):")
    tr_counts = Counter(r1tr.tolist())
    for cls, cnt in sorted(tr_counts.items(), key=lambda x: x[1])[:5]:
        print(f"  class {cls}: {cnt} samples ({100*cnt/len(r1tr):.4f}%)")
    print(f"  max/min ratio: {max(tr_counts.values())/min(tr_counts.values()):.0f}:1")

    print(f"\n{'='*60}\nSeed sensitivity test\n{'='*60}")
    for seed in [42, 0, 1, 7, 123]:
        model = lgb.LGBMClassifier(
            n_estimators=300, max_depth=15, num_leaves=127, learning_rate=0.05,
            class_weight="balanced", min_child_samples=5,
            objective="multiclass", num_class=n_classes,
            n_jobs=-1, random_state=seed, verbose=-1)
        model.fit(Xtr, yt_enc)
        pred_full = model.predict(Xte)
        pred_full = np.clip(np.round(pred_full).astype(np.int32), 0, n_classes - 1)
        pred_known = pred_full[known_mask]
        acc = np.mean(pred_known == yv_enc) * 100

        pred_dist = Counter(pred_known.tolist())
        top_pred, top_count = pred_dist.most_common(1)[0]
        top_pred_orig = enc.inverse_transform([top_pred])[0]
        collapse_pct = 100 * top_count / len(pred_known)

        print(f"  seed={seed:<4} acc={acc:6.2f}%  "
              f"most-predicted-class={top_pred_orig} "
              f"({collapse_pct:.1f}% of all predictions)  "
              f"n_unique_predicted_classes={len(pred_dist)}/{n_classes}")

    print(f"\n{'='*60}")
    print("INTERPRETATION:")
    print("  If most seeds show ~99% accuracy and only seed=42 collapses,")
    print("  this is training instability (use a different seed or add")
    print("  seed-ensembling) -- NOT a real finding about causal features.")
    print("  If MOST seeds collapse, this points to a genuine fragility in")
    print("  this hyperparameter config under the causal (less predictive)")
    print("  feature set -- worth its own footnote in the response letter.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
