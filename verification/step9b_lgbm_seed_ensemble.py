#!/usr/bin/env python3
"""
step9b_lgbm_seed_ensemble.py — Resolution for the LightGBM instability found
in diagnose_lgbm_collapse.py / diagnose_lgbm_stability_fix.py.

Neither removing class_weight='balanced' nor increasing min_child_samples
fixed the seed-to-seed instability -- the paper's documented hyperparameters
create a genuinely multimodal optimization landscape under the corrected
(causal) feature set. The standard, legitimate fix for this exact failure
mode is SEED-ENSEMBLING: average predicted probabilities across several
seeds rather than trusting any single one. This keeps every hyperparameter
exactly as documented in the paper (no deviation needing justification) --
it only changes HOW we report a stable estimate.

Runs this for all four house/resident combinations (not just House A R1)
using N_SEEDS models each, soft-voted (average predict_proba, then argmax).

USAGE:
  python step9b_lgbm_seed_ensemble.py --house_a data\\HouseA --house_b data\\HouseB \\
      --out_dir results --n_seeds 7
"""
import argparse
import json
import os
import time
import numpy as np

from common import load_house
from paper_features import build_features_60

PAPER_LGBM = {
    ("A", "R1"): 98.62, ("A", "R2"): 98.98,
    ("B", "R1"): 99.28, ("B", "R2"): 98.84,
}
SEED_POOL = [42, 0, 1, 7, 123, 55, 99, 17, 8, 2024]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_seeds", type=int, default=7)
    args = parser.parse_args()

    import lightgbm as lgb
    from sklearn.preprocessing import LabelEncoder

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = SEED_POOL[:args.n_seeds]
    print(f"Using {len(seeds)} seeds: {seeds}\n")

    results = {}

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        Xtr, r1tr, r2tr, names = build_features_60(
            train_raw, leak_mode="causal", fill_mode="forward", day_offset=0)
        Xte, r1te, r2te, _ = build_features_60(
            test_raw, leak_mode="causal", fill_mode="forward",
            day_offset=len(train_raw) // 86400)

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            enc = LabelEncoder()
            enc.fit(np.unique(ytr))
            n_classes = len(enc.classes_)
            yt_enc = enc.transform(ytr).astype(np.int32)
            known_mask = np.isin(yte, enc.classes_)
            yv_enc = enc.transform(yte[known_mask]).astype(np.int32)

            proba_sum = None
            individual_accs = []
            t0 = time.time()
            for seed in seeds:
                model = lgb.LGBMClassifier(
                    n_estimators=300, max_depth=15, num_leaves=127,
                    learning_rate=0.05, class_weight="balanced",
                    min_child_samples=5, objective="multiclass",
                    num_class=n_classes, n_jobs=-1, random_state=seed, verbose=-1)
                model.fit(Xtr, yt_enc)
                proba = model.predict_proba(Xte)
                proba_sum = proba if proba_sum is None else proba_sum + proba

                pred_single = np.argmax(proba, axis=1)
                acc_single = np.mean(pred_single[known_mask] == yv_enc) * 100
                individual_accs.append(acc_single)
                print(f"    seed={seed:<4} individual acc={acc_single:6.2f}%")

            train_time = time.time() - t0
            proba_avg = proba_sum / len(seeds)
            pred_ensemble = np.argmax(proba_avg, axis=1)
            acc_ensemble = np.mean(pred_ensemble[known_mask] == yv_enc) * 100

            paper_v = PAPER_LGBM.get((house, res_label))
            print(f"    -> individual: mean={np.mean(individual_accs):.2f}% "
                  f"std={np.std(individual_accs):.2f}% "
                  f"min={min(individual_accs):.2f}% max={max(individual_accs):.2f}%")
            print(f"    -> ENSEMBLE (soft-vote, {len(seeds)} seeds): "
                  f"acc={acc_ensemble:.2f}%  (paper={paper_v}%, "
                  f"delta={acc_ensemble-paper_v:+.2f})  total_train={train_time:.0f}s")

            results[f"{house}_{res_label}"] = {
                "individual_accs": individual_accs,
                "ensemble_acc": acc_ensemble,
                "paper": paper_v,
                "n_seeds": len(seeds),
                "total_train_time": train_time,
            }

    out_path = os.path.join(args.out_dir, "lgbm_seed_ensemble_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nFINAL SUMMARY (ensemble accuracy vs paper)\n{'='*70}")
    for key, r in results.items():
        delta = r["ensemble_acc"] - r["paper"]
        print(f"  {key:<8} ensemble={r['ensemble_acc']:6.2f}%  "
              f"paper={r['paper']:.2f}%  delta={delta:+.2f}  "
              f"(individual seed range: {min(r['individual_accs']):.1f}-"
              f"{max(r['individual_accs']):.1f}%)")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
