#!/usr/bin/env python3
"""
step11_ablation_corrected.py — Rebuilds Table 8/9 and Figure 3 using the
CORRECTED (causal) 60-feature pipeline and the paper's exact GLM
hyperparameters. Averaged across all 4 house/resident combinations,
matching the paper's own methodology for this table.

STATISTICAL METHOD CHANGE: the original analysis used a paired t-test
on per-SECOND correct/incorrect indicators (Table 9), treating ~691,200
highly autocorrelated per-second predictions as independent samples --
this produces badly overconfident p-values (consecutive seconds are
almost always identical due to activity persistence, so the effective
sample size is far smaller than 691,200). This script instead uses a
DAY-BLOCK BOOTSTRAP (resampling whole test days, not individual rows),
which respects the temporal dependency structure and gives an honest CI
for the accuracy delta between each ablated configuration and the full
model.

Configurations (matching paper's Table 6 exactly):
  Full Model        - all 60 features
  No Lag Features    - drop R1_lag_*, R2_lag_* (10 features)   -> 50
  No Cross-Resident  - drop Group D (7 features)               -> 53
  No Conflict Risk   - drop Group E (3 features)                -> 57
  No FP-Growth       - drop Group F (4 features)                -> 56
  Sensors Only       - KEEP ONLY sensor_1..sensor_20 (drop even  -> 20
                       sensor_sum/mean, plus all other groups)

USAGE:
  python step11_ablation_corrected.py --house_a data\\HouseA --house_b data\\HouseB \\
      --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range, train_eval_glm, day_block_bootstrap_delta

COMBOS = [("A", "R1"), ("A", "R2"), ("B", "R1"), ("B", "R2")]


def get_column_groups(names):
    lag_cols = [i for i, n in enumerate(names) if n.startswith("R1_lag_") or n.startswith("R2_lag_")]
    group_d = ["IsSynchronised", "SameCategory", "BothHome", "OneAway",
              "PriorityDiff", "NoiseDiff", "ActivityPairEncoding"]
    group_e = ["TVConflictRisk", "ConflictSeverity", "BathroomConflictRisk"]
    group_f = ["sync_rate_1h", "conflict_rate_1h", "r1_most_freq_1h", "r2_most_freq_1h"]
    cross_res_cols = [i for i, n in enumerate(names) if n in group_d]
    conflict_cols = [i for i, n in enumerate(names) if n in group_e]
    fpgrowth_cols = [i for i, n in enumerate(names) if n in group_f]
    sensor_only_cols = [i for i, n in enumerate(names)
                        if n.startswith("sensor_") and n not in ("sensor_sum", "sensor_mean")]
    return {
        "Full Model": list(range(len(names))),
        "No Lag Features": [i for i in range(len(names)) if i not in lag_cols],
        "No Cross-Resident": [i for i in range(len(names)) if i not in cross_res_cols],
        "No Conflict Risk": [i for i in range(len(names)) if i not in conflict_cols],
        "No FP-Growth": [i for i in range(len(names)) if i not in fpgrowth_cols],
        "Sensors Only": sensor_only_cols,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    glm_template = get_paper_models()["GLM"]

    # Collect per-combo, per-config: accuracy + correct_indicator (for bootstrap)
    per_config_accs = {}   # config_name -> list of 4 accuracies (one per combo)
    per_config_indicators = {}  # config_name -> list of 4 correct_indicator arrays

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw)//86400)
        groups = get_column_groups(names)

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            for config_name, cols in groups.items():
                r = train_eval_glm(glm_template, Xtr[:, cols], ytr, Xte[:, cols], yte,
                                   return_predictions=True)
                print(f"    {config_name:<20} acc={r['acc']:.2f}%  "
                      f"({len(cols)}/{len(names)} features)")
                per_config_accs.setdefault(config_name, []).append(r["acc"])
                per_config_indicators.setdefault(config_name, []).append(
                    (r["correct_indicator"], args.test_days))

    # Aggregate mean +/- std (matching Table 8 format)
    print(f"\n{'='*70}\nTABLE 8: Ablation results (mean +/- std across 4 combos)\n{'='*70}")
    full_accs = per_config_accs["Full Model"]
    full_mean = np.mean(full_accs)
    results = {}
    for config_name, accs in per_config_accs.items():
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        delta = mean_acc - full_mean
        print(f"  {config_name:<20} {mean_acc:6.2f}% +/- {std_acc:5.2f}%   "
              f"delta={delta:+.2f}%")
        results[config_name] = {"mean_acc": mean_acc, "std_acc": std_acc,
                                "delta": delta, "per_combo_accs": accs}

    # Day-block bootstrap for delta CI (pooling all 4 combos' test indicators
    # into one long day-block sequence per configuration)
    print(f"\n{'='*70}\nTABLE 9: Day-block bootstrap CIs (replacing invalid per-second t-test)\n{'='*70}")
    full_indicators = per_config_indicators["Full Model"]
    for config_name, indicators in per_config_indicators.items():
        if config_name == "Full Model":
            continue
        # concatenate all 4 combos' indicators (and their day counts) for pooled bootstrap
        combo_deltas = []
        for (ind_config, ndays_config), (ind_full, ndays_full) in zip(indicators, full_indicators):
            mean_d, lo, hi = day_block_bootstrap_delta(
                ind_config, ind_full, ndays_config, n_boot=args.n_boot)
            combo_deltas.append((mean_d, lo, hi))
        avg_mean = np.mean([d[0] for d in combo_deltas])
        avg_lo = np.mean([d[1] for d in combo_deltas])
        avg_hi = np.mean([d[2] for d in combo_deltas])
        significant = not (avg_lo <= 0 <= avg_hi)
        print(f"  {config_name:<20} delta={avg_mean:+.2f}pp  "
              f"95% CI=[{avg_lo:+.2f}, {avg_hi:+.2f}]  "
              f"{'SIGNIFICANT' if significant else 'not significant (CI includes 0)'}")
        results[config_name]["bootstrap_ci"] = [avg_lo, avg_hi]
        results[config_name]["bootstrap_significant"] = significant

    out_path = os.path.join(args.out_dir, "ablation_corrected.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                       for kk, vv in v.items()} for k, v in results.items()},
                  f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
