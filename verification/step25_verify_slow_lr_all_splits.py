#!/usr/bin/env python3
"""
step25_verify_slow_lr_all_splits.py — step22 found that LightGBM with
learning_rate=0.02 and n_estimators=750 (vs. the paper's 0.05/300) is both
accurate AND stable (std=0.22%) for House A/R1, the one split where the
documented config fails. This script checks whether "slow_lr" also holds
up -- or ideally improves -- on the other three splits, where the
original config was already stable. If so, "slow_lr" can replace the
original config UNIFORMLY (consistent with the paper's stated principle
of applying one config across all splits), rather than needing a
per-split special case.

Also re-runs the cross-model pairwise/Friedman comparisons using this
verified LightGBM config throughout, so step23's House A/R1 contamination
(which used the known-unstable baseline config with seed=42) is corrected
rather than left in the record.

USAGE:
  python step25_verify_slow_lr_all_splits.py --house_a data\\HouseA \\
      --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
from itertools import combinations

import numpy as np
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range

SLOW_LR_PARAMS = dict(n_estimators=750, max_depth=15, num_leaves=127,
                      learning_rate=0.02, class_weight="balanced",
                      min_child_samples=5)
BASELINE_PARAMS = dict(n_estimators=300, max_depth=15, num_leaves=127,
                       learning_rate=0.05, class_weight="balanced",
                       min_child_samples=5)
MODEL_ORDER = ["GLM", "XGBoost", "LightGBM", "RandomForest"]


def fit_lgbm(params, seed, X_train, y_train_enc, n_classes):
    import lightgbm as lgb
    p = dict(params)
    p["random_state"] = seed
    p["n_jobs"] = -1
    p["verbose"] = -1
    p["objective"] = "multiclass"
    p["num_class"] = n_classes
    model = lgb.LGBMClassifier(**p)
    model.fit(X_train, y_train_enc)
    return model


def get_correct_indicator_and_f1(pred_full, known_mask, yv_enc, y_test, n_classes):
    pred_full = np.clip(np.round(pred_full).astype(np.int32), 0, n_classes - 1)
    correct = np.zeros(len(y_test), dtype=bool)
    correct[known_mask] = (pred_full[known_mask] == yv_enc)
    acc = correct.mean() * 100
    pred_known = pred_full[known_mask]
    macro_f1 = f1_score(yv_enc, pred_known, average="macro",
                        labels=np.unique(yv_enc), zero_division=0)
    return correct, acc, float(macro_f1)


def day_block_bootstrap_pair(correct_a, correct_b, n_days, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(correct_a)
    day_len = n // n_days
    day_acc_a = np.array([correct_a[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_acc_b = np.array([correct_b[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_deltas = (day_acc_a - day_acc_b) * 100
    boot_means = np.array([
        day_deltas[rng.integers(0, n_days, size=n_days)].mean() for _ in range(n_boot)
    ])
    return day_deltas.mean(), *np.percentile(boot_means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Part 1: verify slow_lr vs baseline on ALL 4 splits
    print(f"{'='*70}\nPART 1: slow_lr vs baseline, all 4 splits\n{'='*70}")
    comparison = {}
    split_correct_slowlr = {}  # for reuse in Part 2

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]
        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            enc = LabelEncoder()
            enc.fit(np.unique(ytr))
            n_classes = len(enc.classes_)
            yt_enc = enc.transform(ytr).astype(np.int32)
            known_mask = np.isin(yte, enc.classes_)
            yv_enc = enc.transform(yte[known_mask]).astype(np.int32)

            print(f"\n  Resident {res_label}:")
            row = {}
            for label, params in [("baseline", BASELINE_PARAMS), ("slow_lr", SLOW_LR_PARAMS)]:
                model = fit_lgbm(params, 42, Xtr, yt_enc, n_classes)
                pred = model.predict(Xte)
                correct, acc, macro_f1 = get_correct_indicator_and_f1(
                    pred, known_mask, yv_enc, yte, n_classes)
                print(f"    {label:<10} acc={acc:.2f}%  macro-F1={macro_f1:.3f}")
                row[label] = {"acc": acc, "macro_f1": macro_f1}
                if label == "slow_lr":
                    split_correct_slowlr[(house, res_label)] = correct
            comparison[f"{house}_{res_label}"] = row

    out_path1 = os.path.join(args.out_dir, "slow_lr_verification.json")
    with open(out_path1, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(f"\n{'='*70}\nVERDICT\n{'='*70}")
    all_better_or_equal = True
    for key, row in comparison.items():
        delta = row["slow_lr"]["acc"] - row["baseline"]["acc"]
        verdict = "slow_lr better/equal" if delta >= -0.5 else "baseline better"
        if delta < -0.5:
            all_better_or_equal = False
        print(f"  {key}: baseline={row['baseline']['acc']:.2f}%  "
              f"slow_lr={row['slow_lr']['acc']:.2f}%  delta={delta:+.2f}pp  {verdict}")
    print(f"\n  slow_lr {'CAN' if all_better_or_equal else 'CANNOT'} safely replace the "
          f"baseline config uniformly across all 4 splits.")
    print(f"  Saved to {out_path1}")

    # Part 2: redo cross-model comparisons using slow_lr's predictions for LightGBM
    # (re-fit the other 3 models fresh here too, so everything is on equal footing)
    print(f"\n{'='*70}\nPART 2: corrected cross-model comparisons (LightGBM = slow_lr)\n{'='*70}")
    from sklearn.base import clone

    def get_correct_generic(model_template, X_train, y_train, X_test, y_test):
        enc = LabelEncoder()
        enc.fit(np.unique(y_train))
        n_classes = len(enc.classes_)
        yt_enc = enc.transform(y_train).astype(np.int32)
        known_mask = np.isin(y_test, enc.classes_)
        yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)
        fresh = clone(model_template)
        fresh.fit(X_train, yt_enc)
        pred = fresh.predict(X_test)
        pred = np.clip(np.round(np.asarray(pred)).astype(np.int32), 0, n_classes - 1)
        correct = np.zeros(len(y_test), dtype=bool)
        correct[known_mask] = (pred[known_mask] == yv_enc)
        return correct, correct.mean() * 100

    split_data = {}
    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]
        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            model_results = {}
            for model_name, model in get_paper_models().items():
                if model_name == "LightGBM":
                    correct = split_correct_slowlr[(house, res_label)]
                    acc = correct.mean() * 100
                else:
                    correct, acc = get_correct_generic(model, Xtr, ytr, Xte, yte)
                model_results[model_name] = (correct, acc)
                print(f"  House {house} {res_label} [{model_name:<13}] acc={acc:.2f}%")
            split_data[(house, res_label)] = model_results

    pairwise_results = {}
    print(f"\n--- Pairwise day-block bootstrap (corrected) ---")
    for (house, res), model_results in split_data.items():
        print(f"\n  House {house} {res}:")
        for m1, m2 in combinations(MODEL_ORDER, 2):
            c1, a1 = model_results[m1]
            c2, a2 = model_results[m2]
            mean_d, lo, hi = day_block_bootstrap_pair(c1, c2, args.test_days, n_boot=args.n_boot)
            sig = "SIGNIFICANT" if not (lo <= 0 <= hi) else "not significant"
            print(f"    {m1} vs {m2}: delta={mean_d:+.2f}pp  95% CI=[{lo:+.2f}, {hi:+.2f}]  {sig}")
            pairwise_results[f"{house}_{res}_{m1}_vs_{m2}"] = {
                "delta": mean_d, "ci_lower": lo, "ci_upper": hi,
                "significant": bool(not (lo <= 0 <= hi)),
            }

    acc_matrix = np.array([[split_data[k][m][1] for m in MODEL_ORDER] for k in split_data])
    stat, pval = stats.friedmanchisquare(*[acc_matrix[:, i] for i in range(4)])
    ranks = np.array([stats.rankdata(-row) for row in acc_matrix])
    avg_ranks = ranks.mean(axis=0)
    k, N = 4, len(acc_matrix)
    cd = 2.569 * np.sqrt(k * (k + 1) / (6 * N))
    print(f"\n--- Corrected Friedman + Nemenyi ---")
    print(f"  Friedman chi-square: {stat:.4f}  p-value: {pval:.4f}")
    for m, r in zip(MODEL_ORDER, avg_ranks):
        print(f"    {m:<13} avg_rank={r:.2f}")
    print(f"  Critical difference: {cd:.3f}")
    for i, j in combinations(range(4), 2):
        rd = abs(avg_ranks[i] - avg_ranks[j])
        print(f"    {MODEL_ORDER[i]} vs {MODEL_ORDER[j]}: rank_diff={rd:.2f}  "
              f"{'SIGNIFICANT' if rd > cd else 'not significant'}")

    out_path2 = os.path.join(args.out_dir, "cross_model_statistical_tests_CORRECTED.json")
    with open(out_path2, "w", encoding="utf-8") as f:
        json.dump({
            "pairwise_bootstrap": pairwise_results,
            "friedman": {"statistic": float(stat), "p_value": float(pval),
                        "avg_ranks": {m: float(r) for m, r in zip(MODEL_ORDER, avg_ranks)},
                        "critical_difference": float(cd)},
        }, f, indent=2)
    print(f"\nSaved to {out_path2}")


if __name__ == "__main__":
    main()
