#!/usr/bin/env python3
"""
step28_macro_f1_statistical_tests.py — Extends the cross-model statistical
comparison (step25/Section 5.2) to macro-F1, not just accuracy. Addresses
a reviewer point: under severe class imbalance, macro-F1 is arguably more
important than accuracy, but only accuracy was statistically compared
across models.

DESIGN NOTE ON DAY-LEVEL MACRO-F1: unlike accuracy (a simple per-row
average, trivially computable per day), macro-F1 is itself an aggregate
statistic (average of per-class F1). To day-block bootstrap it validly,
we compute macro-F1 SEPARATELY FOR EACH TEST DAY (using only that day's
predictions and true labels, averaged over whichever classes appear that
day), producing one macro-F1 value per day per model. This gives 8 (or
fewer, if a class never recurs) macro-F1 values per model per split, which
we then day-block bootstrap exactly as we did for accuracy. This is
noisier than the single 8-day-aggregate macro-F1 reported in Table 10,
since rare classes may have very few occurrences within any single day --
we report this limitation directly rather than hide it.

USAGE:
  python step28_macro_f1_statistical_tests.py --house_a data\\HouseA \\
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
from sklearn.base import clone

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range

MODEL_ORDER = ["GLM", "XGBoost", "LightGBM", "RandomForest"]


def per_day_macro_f1(y_true, y_pred, known_mask, day_ids, n_classes_seen):
    """Returns an array of per-day macro-F1 values (one per unique day in
    day_ids), computed independently within each day using only that
    day's known-class rows. Days with zero known-class rows are skipped."""
    unique_days = np.unique(day_ids)
    values = []
    valid_days = []
    for d in unique_days:
        mask = (day_ids == d) & known_mask
        if mask.sum() == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        present_classes = np.unique(yt)
        if len(present_classes) == 0:
            continue
        f1 = f1_score(yt, yp, average="macro", labels=present_classes, zero_division=0)
        values.append(f1)
        valid_days.append(d)
    return np.array(values), np.array(valid_days)


def day_block_bootstrap_macrof1_delta(day_f1_a, day_f1_b, n_boot=2000, seed=0):
    """Bootstrap CI for the mean per-day macro-F1 DELTA (a - b), resampling
    which days are included (requires day_f1_a and day_f1_b to be aligned
    to the same set of days, same length, same order)."""
    rng = np.random.default_rng(seed)
    n_days = len(day_f1_a)
    day_deltas = (day_f1_a - day_f1_b)  # in macro-F1 units (0-1 scale)
    boot_means = np.array([
        day_deltas[rng.integers(0, n_days, size=n_days)].mean() for _ in range(n_boot)
    ])
    mean_delta = day_deltas.mean()
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])
    return mean_delta, ci_lower, ci_upper


def get_predictions(model_template, X_train, y_train, X_test, y_test):
    """Fits a model and returns (y_test, y_pred_full, known_mask) with
    predictions in ORIGINAL label space (not encoded), consistent with
    the per_day_macro_f1 helper above."""
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)

    model = clone(model_template)
    model.fit(X_train, yt_enc)
    pred_enc = model.predict(X_test)
    pred_enc = np.clip(np.round(np.asarray(pred_enc)).astype(np.int32), 0, n_classes - 1)
    # map back to original label space for classes we know about; unknown
    # rows get a dummy value that will never match (already excluded via known_mask)
    pred_orig = np.full(len(y_test), -999, dtype=np.int64)
    pred_orig[known_mask] = enc.inverse_transform(pred_enc[known_mask])
    return y_test, pred_orig, known_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    split_day_f1 = {}   # (house, res) -> {model: per_day_f1_array}
    split_overall_f1 = {}  # (house, res) -> {model: overall_macro_f1}

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*70}\nHouse {house}\n{'='*70}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]
        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)
        test_day_ids = np.arange(len(test_raw)) // 86400

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            model_day_f1 = {}
            model_overall_f1 = {}
            for model_name, model_template in get_paper_models().items():
                y_true, y_pred, known_mask = get_predictions(model_template, Xtr, ytr, Xte, yte)
                day_f1, valid_days = per_day_macro_f1(y_true, y_pred, known_mask,
                                                       test_day_ids, None)
                overall_f1 = f1_score(y_true[known_mask], y_pred[known_mask],
                                      average="macro", labels=np.unique(y_true[known_mask]),
                                      zero_division=0)
                print(f"    [{model_name:<13}] overall macro-F1={overall_f1:.3f}  "
                      f"per-day mean={day_f1.mean():.3f}  per-day std={day_f1.std():.3f}  "
                      f"(n_days={len(day_f1)})")
                model_day_f1[model_name] = day_f1
                model_overall_f1[model_name] = overall_f1
            split_day_f1[(house, res_label)] = model_day_f1
            split_overall_f1[(house, res_label)] = model_overall_f1

    # (A) Day-block bootstrap pairwise comparison on macro-F1, per split
    print(f"\n{'='*70}\n(A) Day-block bootstrap pairwise macro-F1 comparisons\n{'='*70}")
    pairwise_results = {}
    for (house, res), model_f1 in split_day_f1.items():
        print(f"\n  House {house} {res}:")
        for m1, m2 in combinations(MODEL_ORDER, 2):
            f1_a, f1_b = model_f1[m1], model_f1[m2]
            mean_d, lo, hi = day_block_bootstrap_macrof1_delta(f1_a, f1_b, n_boot=args.n_boot)
            sig = "SIGNIFICANT" if not (lo <= 0 <= hi) else "not significant"
            print(f"    {m1} vs {m2}: delta={mean_d:+.4f}  95% CI=[{lo:+.4f}, {hi:+.4f}]  {sig}")
            pairwise_results[f"{house}_{res}_{m1}_vs_{m2}"] = {
                "delta": float(mean_d), "ci_lower": float(lo), "ci_upper": float(hi),
                "significant": bool(not (lo <= 0 <= hi)),
            }

    # (B) Friedman + Nemenyi across splits, using overall (8-day) macro-F1
    print(f"\n{'='*70}\n(B) Friedman test + Nemenyi post-hoc (macro-F1, across splits)\n{'='*70}")
    f1_matrix = np.array([[split_overall_f1[k][m] for m in MODEL_ORDER] for k in split_overall_f1])
    stat, pval = stats.friedmanchisquare(*[f1_matrix[:, i] for i in range(4)])
    ranks = np.array([stats.rankdata(-row) for row in f1_matrix])
    avg_ranks = ranks.mean(axis=0)
    k, N = 4, len(f1_matrix)
    cd = 2.569 * np.sqrt(k * (k + 1) / (6 * N))
    print(f"  Friedman chi-square: {stat:.4f}  p-value: {pval:.4f}  (n_splits={N}, low power caveat applies)")
    for m, r in zip(MODEL_ORDER, avg_ranks):
        print(f"    {m:<13} avg_rank={r:.2f}")
    print(f"  Critical difference: {cd:.3f}")
    friedman_result = {"statistic": float(stat), "p_value": float(pval),
                       "avg_ranks": {m: float(r) for m, r in zip(MODEL_ORDER, avg_ranks)},
                       "critical_difference": float(cd)}
    for i, j in combinations(range(4), 2):
        rd = abs(avg_ranks[i] - avg_ranks[j])
        sig = "SIGNIFICANT" if rd > cd else "not significant"
        print(f"    {MODEL_ORDER[i]} vs {MODEL_ORDER[j]}: rank_diff={rd:.2f}  {sig}")

    out_path = os.path.join(args.out_dir, "macro_f1_statistical_tests.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "pairwise_bootstrap_macrof1": pairwise_results,
            "friedman_macrof1": friedman_result,
            "overall_macro_f1_by_split": {f"{k[0]}_{k[1]}": v for k, v in split_overall_f1.items()},
        }, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("\nNote: per-day macro-F1 is noisier than the 8-day-aggregate macro-F1 in")
    print("Table 10, since rare classes may have very few occurrences within a single")
    print("day. Pairwise bootstrap results should be read with this in mind.")


if __name__ == "__main__":
    main()
