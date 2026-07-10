#!/usr/bin/env python3
"""
step23_cross_model_statistical_tests.py — Adds formal statistical
comparison between the four ML models, addressing a reviewer point that
the paper only compares average accuracy without any significance test
(e.g. Friedman, Nemenyi, McNemar, paired bootstrap).

Two complementary analyses:

  (A) Day-block bootstrap pairwise comparison, PER SPLIT: for each of
      the 4 house/resident splits, and each of the 6 model pairs, resamples
      whole test days (not individual seconds, for the same autocorrelation
      reason established for the ablation study) to get a 95% CI on the
      accuracy difference between two models on that split's test set.

  (B) Friedman test + Nemenyi post-hoc, ACROSS splits: the classical
      approach (Demsar 2006) for comparing multiple classifiers across
      multiple datasets. Treats each of the 4 house/resident splits as one
      "dataset," ranks the 4 models within each split by accuracy, and
      tests whether the average ranks differ significantly. NOTE: with
      only 4 splits this test has low statistical power -- reported
      honestly as a standard-but-underpowered analysis, not definitive.

USAGE:
  python step23_cross_model_statistical_tests.py --house_a data\\HouseA \\
      --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
from itertools import combinations

import numpy as np
from scipy import stats

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range, train_eval_glm

MODEL_ORDER = ["GLM", "XGBoost", "LightGBM", "RandomForest"]


def get_correct_indicator(model_template, X_train, y_train, X_test, y_test):
    """Fits a model and returns the per-row correct/incorrect boolean array
    (unknown-class test rows count as incorrect), reusing the same safe
    encoding pattern as everywhere else in this project."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.base import clone

    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)
    yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)

    params = model_template.get_params()
    try:
        import lightgbm as lgb
        if isinstance(model_template, lgb.LGBMClassifier):
            params["objective"] = "multiclass"
            params["num_class"] = n_classes
    except ImportError:
        pass
    fresh = clone(model_template)
    fresh.fit(X_train, yt_enc)

    pred_full = fresh.predict(X_test)
    pred_full = np.clip(np.round(np.asarray(pred_full)).astype(np.int32), 0, n_classes - 1)

    correct = np.zeros(len(y_test), dtype=bool)
    correct[known_mask] = (pred_full[known_mask] == yv_enc)
    acc = correct.mean() * 100
    return correct, acc


def day_block_bootstrap_pair(correct_a, correct_b, n_days, n_boot=2000, seed=0):
    """Bootstrap CI for the accuracy DELTA (a - b), resampling whole days."""
    rng = np.random.default_rng(seed)
    n = len(correct_a)
    day_len = n // n_days
    day_acc_a = np.array([correct_a[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_acc_b = np.array([correct_b[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_deltas = (day_acc_a - day_acc_b) * 100

    boot_means = np.array([
        day_deltas[rng.integers(0, n_days, size=n_days)].mean() for _ in range(n_boot)
    ])
    mean_delta = day_deltas.mean()
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])
    return mean_delta, ci_lower, ci_upper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Collect per-split, per-model: correct indicator + accuracy
    split_data = {}  # (house, res) -> {model: (correct_array, acc)}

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
            print(f"\n  Resident {res_label}")
            model_results = {}
            for model_name, model in get_paper_models().items():
                correct, acc = get_correct_indicator(model, Xtr, ytr, Xte, yte)
                print(f"    [{model_name:<13}] acc={acc:.2f}%")
                model_results[model_name] = (correct, acc)
            split_data[(house, res_label)] = model_results

    # (A) Day-block bootstrap pairwise comparison, per split
    print(f"\n{'='*70}\n(A) Day-block bootstrap pairwise comparisons (per split)\n{'='*70}")
    pairwise_results = {}
    for (house, res), model_results in split_data.items():
        print(f"\n  House {house} {res}:")
        available_models = [m for m in MODEL_ORDER if m in model_results]
        for m1, m2 in combinations(available_models, 2):
            correct1, acc1 = model_results[m1]
            correct2, acc2 = model_results[m2]
            mean_d, lo, hi = day_block_bootstrap_pair(
                correct1, correct2, args.test_days, n_boot=args.n_boot)
            sig = "SIGNIFICANT" if not (lo <= 0 <= hi) else "not significant"
            print(f"    {m1} vs {m2}: delta={mean_d:+.2f}pp  "
                  f"95% CI=[{lo:+.2f}, {hi:+.2f}]  {sig}")
            pairwise_results[f"{house}_{res}_{m1}_vs_{m2}"] = {
                "delta": mean_d, "ci_lower": lo, "ci_upper": hi,
                "significant": bool(not (lo <= 0 <= hi)),
            }

    # (B) Friedman test + Nemenyi post-hoc, across splits
    print(f"\n{'='*70}\n(B) Friedman test + Nemenyi post-hoc (across 4 splits)\n{'='*70}")
    acc_matrix = []  # rows = splits, cols = models (in MODEL_ORDER)
    split_labels = []
    for (house, res), model_results in split_data.items():
        row = [model_results[m][1] for m in MODEL_ORDER if m in model_results]
        if len(row) == len(MODEL_ORDER):
            acc_matrix.append(row)
            split_labels.append(f"{house}_{res}")
    acc_matrix = np.array(acc_matrix)  # shape (n_splits, n_models)

    friedman_result = {}
    if len(acc_matrix) >= 3 and acc_matrix.shape[1] >= 3:
        stat, pval = stats.friedmanchisquare(*[acc_matrix[:, i] for i in range(acc_matrix.shape[1])])
        print(f"  Friedman chi-square: {stat:.4f}  p-value: {pval:.4f}")
        print(f"  (NOTE: only {len(acc_matrix)} splits/blocks -- low power; "
              f"interpret cautiously)")
        friedman_result = {"statistic": float(stat), "p_value": float(pval),
                           "n_splits": len(acc_matrix)}

        # ranks per split (1=best/highest accuracy)
        ranks = np.array([stats.rankdata(-row) for row in acc_matrix])
        avg_ranks = ranks.mean(axis=0)
        print(f"\n  Average ranks (1=best):")
        for m, r in zip(MODEL_ORDER, avg_ranks):
            print(f"    {m:<13} avg_rank={r:.2f}")
        friedman_result["avg_ranks"] = {m: float(r) for m, r in zip(MODEL_ORDER, avg_ranks)}

        # Nemenyi post-hoc (manual implementation: critical difference)
        k = acc_matrix.shape[1]  # n models
        N = acc_matrix.shape[0]  # n splits
        # studentized range critical value for alpha=0.05 (standard table value for k=4)
        q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728}.get(k, 2.569)
        cd = q_alpha * np.sqrt(k * (k + 1) / (6 * N))
        print(f"\n  Nemenyi critical difference (alpha=0.05): {cd:.3f}")
        print(f"  (models with average-rank difference > {cd:.3f} are "
              f"significantly different)")
        for i, j in combinations(range(k), 2):
            rank_diff = abs(avg_ranks[i] - avg_ranks[j])
            sig = "SIGNIFICANT" if rank_diff > cd else "not significant"
            print(f"    {MODEL_ORDER[i]} vs {MODEL_ORDER[j]}: "
                  f"rank_diff={rank_diff:.2f}  {sig}")
        friedman_result["critical_difference"] = float(cd)
    else:
        print("  Not enough splits/models for a meaningful Friedman test "
              "(need >=3 blocks and >=3 models).")

    out_path = os.path.join(args.out_dir, "cross_model_statistical_tests.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"pairwise_bootstrap": pairwise_results,
                  "friedman_nemenyi": friedman_result}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
