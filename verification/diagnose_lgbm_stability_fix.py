#!/usr/bin/env python3
"""
diagnose_lgbm_stability_fix.py — Follow-up to diagnose_lgbm_collapse.py.

Tests two hypotheses for WHY LightGBM collapses on House A R1 causal
features across most seeds, using the SAME 5 seeds for direct comparison:

  Variant 1: class_weight=None (removes balanced weighting entirely)
             -- if this stabilizes all 5 seeds, confirms that balanced
             weighting + leaf-wise growth + extreme imbalance (215:1) is
             the destabilizing interaction.

  Variant 2: class_weight='balanced' kept, but min_child_samples raised
             from 5 to 30 -- more regularization on leaf splits, testing
             whether this restores stability WITHOUT abandoning the
             paper's documented choice to use balanced weighting.

USAGE:
  python diagnose_lgbm_stability_fix.py --house_a data\\HouseA --out_dir results
"""
import argparse
import numpy as np
from collections import Counter

from common import load_house
from paper_features import build_features_60


def run_variant(name, lgb_kwargs, Xtr, yt_enc, Xte, yv_enc, known_mask, n_classes, seeds):
    import lightgbm as lgb
    print(f"\n--- Variant: {name} ---")
    accs = []
    for seed in seeds:
        kwargs = dict(lgb_kwargs)
        kwargs["random_state"] = seed
        model = lgb.LGBMClassifier(**kwargs)
        model.fit(Xtr, yt_enc)
        pred_full = model.predict(Xte)
        pred_full = np.clip(np.round(pred_full).astype(np.int32), 0, n_classes - 1)
        pred_known = pred_full[known_mask]
        acc = np.mean(pred_known == yv_enc) * 100
        accs.append(acc)
        top_pred, top_count = Counter(pred_known.tolist()).most_common(1)[0]
        print(f"  seed={seed:<4} acc={acc:6.2f}%  "
              f"top-predicted-class-share={100*top_count/len(pred_known):.1f}%")
    print(f"  -> mean={np.mean(accs):.2f}%  std={np.std(accs):.2f}%  "
          f"min={min(accs):.2f}%  max={max(accs):.2f}%")
    return accs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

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

    seeds = [42, 0, 1, 7, 123]  # same seeds as diagnose_lgbm_collapse.py

    base_kwargs = dict(
        n_estimators=300, max_depth=15, num_leaves=127, learning_rate=0.05,
        objective="multiclass", num_class=n_classes, n_jobs=-1, verbose=-1)

    results = {}
    results["baseline (balanced, min_child=5)"] = run_variant(
        "baseline: class_weight=balanced, min_child_samples=5",
        {**base_kwargs, "class_weight": "balanced", "min_child_samples": 5},
        Xtr, yt_enc, Xte, yv_enc, known_mask, n_classes, seeds)

    results["variant1 (no class_weight)"] = run_variant(
        "Variant 1: class_weight=None, min_child_samples=5",
        {**base_kwargs, "class_weight": None, "min_child_samples": 5},
        Xtr, yt_enc, Xte, yv_enc, known_mask, n_classes, seeds)

    results["variant2 (min_child=30)"] = run_variant(
        "Variant 2: class_weight=balanced, min_child_samples=30",
        {**base_kwargs, "class_weight": "balanced", "min_child_samples": 30},
        Xtr, yt_enc, Xte, yv_enc, known_mask, n_classes, seeds)

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for name, accs in results.items():
        print(f"  {name:<45} mean={np.mean(accs):6.2f}%  std={np.std(accs):5.2f}%")

    print("\nINTERPRETATION:")
    print("  Low std (~few pp) across seeds = stable fix -> adopt that variant")
    print("  for the corrected pipeline, and note the deviation from the")
    print("  paper's original LightGBM config with justification.")
    print("  If ALL variants remain unstable, multi-seed averaging (report")
    print("  mean +/- std over N seeds) is the honest fallback.")


if __name__ == "__main__":
    main()
