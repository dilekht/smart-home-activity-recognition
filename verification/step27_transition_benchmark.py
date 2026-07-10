#!/usr/bin/env python3
"""
step27_transition_benchmark.py — Directly addresses R2.1, the single
most substantial remaining reviewer point: "I want to see an evaluation
where you predict only the 'transitions' between activities rather than
every second of the day to prove the model is actually learning behavior
instead of just repeating the last known state."

Built fresh on the CORRECTED causal 60-feature pipeline (not reused from
any earlier, differently-verified work), since this evaluation's whole
point is to test the model's real learning against a leakage-free
baseline -- reusing possibly-leaky prior numbers would defeat the
purpose.

DESIGN:
  A "transition point" at test-set row t is any row where the true
  activity changes: a_t != a_{t-1}. At every such point, naive
  persistence (predict a_t = a_{t-1}) is WRONG BY DEFINITION -- this is
  the structural fact that makes this evaluation diagnostic. We restrict
  evaluation to these rows only and compare three things:

  1. TRAINED MODEL accuracy at transition points (top-1 and top-3, using
     predict_proba) -- does the model, when persistence cannot help it
     at all, still predict correctly?
  2. FIRST-ORDER MARKOV baseline: for each activity, the historically
     most common NEXT activity (learned from TRAINING data's actual
     transitions only). This is a much fairer baseline than persistence
     -- it tests whether the model learns more than a simple
     activity-to-activity transition frequency table.
  3. NAIVE PERSISTENCE baseline: included for illustration; by
     construction this is exactly 0% at true transitions, directly
     demonstrating why per-second overall accuracy was misleading.

  Statistical comparison (model vs. Markov baseline) uses the same
  day-block bootstrap established elsewhere in this project, resampling
  which days' transition points are included rather than individual
  points, to avoid overstating precision.

USAGE:
  python step27_transition_benchmark.py --house_a data\\HouseA --house_b data\\HouseB \\
      --out_dir results --models GLM XGBoost LightGBM RandomForest
  (add --models GLM to run only GLM, for a faster first pass)
"""
import argparse
import json
import os
from collections import defaultdict, Counter

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.base import clone

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range


def build_markov_baseline(train_labels):
    """Learns P(next activity | current activity) from TRAINING data's
    actual observed transitions only (never from test data). Returns a
    dict: current_activity -> most common next activity."""
    transition_counts = defaultdict(Counter)
    for t in range(1, len(train_labels)):
        prev, curr = int(train_labels[t - 1]), int(train_labels[t])
        if curr != prev:
            transition_counts[prev][curr] += 1
    markov_next = {prev: counts.most_common(1)[0][0]
                   for prev, counts in transition_counts.items()}
    # global fallback for a "current" activity never seen transitioning in
    # training (predict the single most common activity overall)
    fallback = Counter(train_labels.tolist()).most_common(1)[0][0]
    return markov_next, fallback


def day_block_bootstrap_delta_sparse(correct_a, correct_b, day_ids, n_boot=2000, seed=0):
    """Day-block bootstrap for the accuracy DELTA (a - b), where
    correct_a/correct_b are boolean arrays over a SPARSE, possibly
    unevenly-distributed subset of rows (transition points only), and
    day_ids gives each row's originating day index (0-indexed) so we can
    resample by day even though rows aren't evenly spaced within days."""
    rng = np.random.default_rng(seed)
    unique_days = np.unique(day_ids)
    n_days = len(unique_days)

    day_acc_a, day_acc_b = [], []
    for d in unique_days:
        mask = day_ids == d
        if mask.sum() == 0:
            continue
        day_acc_a.append(correct_a[mask].mean())
        day_acc_b.append(correct_b[mask].mean())
    day_acc_a, day_acc_b = np.array(day_acc_a), np.array(day_acc_b)
    day_deltas = (day_acc_a - day_acc_b) * 100

    boot_means = np.array([
        day_deltas[rng.integers(0, len(day_deltas), size=len(day_deltas))].mean()
        for _ in range(n_boot)
    ])
    mean_delta = day_deltas.mean()
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])
    return mean_delta, ci_lower, ci_upper


def evaluate_transitions(model_template, X_train, y_train, X_test, y_test,
                         test_day_ids, n_boot=2000):
    """Trains model_template, evaluates top-1/top-3 accuracy restricted to
    transition points, and compares against Markov + persistence
    baselines with a day-block bootstrap significance test."""
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)

    model = clone(model_template)
    model.fit(X_train, yt_enc)

    # transition points within the KNOWN-class subset of the test set
    transition_mask_full = np.zeros(len(y_test), dtype=bool)
    transition_mask_full[1:] = y_test[1:] != y_test[:-1]
    eval_mask = transition_mask_full & known_mask
    n_transitions = eval_mask.sum()

    X_eval = X_test[eval_mask]
    y_eval = y_test[eval_mask]
    y_eval_enc = enc.transform(y_eval).astype(np.int32)
    prev_activity_eval = y_test[np.where(eval_mask)[0] - 1]  # activity just BEFORE each transition
    day_ids_eval = test_day_ids[eval_mask]

    # --- trained model: top-1 and top-3 via predict_proba ---
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_eval)
    else:
        # shouldn't happen for our 4 models, but guard anyway
        pred = model.predict(X_eval)
        proba = np.zeros((len(pred), n_classes))
        proba[np.arange(len(pred)), np.clip(pred.astype(int), 0, n_classes - 1)] = 1.0

    top1_pred_enc = np.argmax(proba, axis=1)
    top3_pred_enc = np.argsort(-proba, axis=1)[:, :3]

    model_top1_correct = (top1_pred_enc == y_eval_enc)
    model_top3_correct = np.array([y_eval_enc[i] in top3_pred_enc[i] for i in range(len(y_eval_enc))])

    # --- Markov baseline (learned from TRAINING transitions only) ---
    markov_next, fallback = build_markov_baseline(y_train)
    markov_pred = np.array([markov_next.get(int(a), fallback) for a in prev_activity_eval])
    markov_correct = (markov_pred == y_eval)

    # --- naive persistence baseline (should be exactly 0 by construction) ---
    persistence_correct = (prev_activity_eval == y_eval)

    # --- significance: model top-1 vs Markov baseline ---
    mean_delta, ci_lo, ci_hi = day_block_bootstrap_delta_sparse(
        model_top1_correct, markov_correct, day_ids_eval, n_boot=n_boot)

    return {
        "n_transitions": int(n_transitions),
        "model_top1_acc": float(model_top1_correct.mean() * 100),
        "model_top3_acc": float(model_top3_correct.mean() * 100),
        "markov_acc": float(markov_correct.mean() * 100),
        "persistence_acc": float(persistence_correct.mean() * 100),
        "model_vs_markov_delta": float(mean_delta),
        "model_vs_markov_ci": [float(ci_lo), float(ci_hi)],
        "model_vs_markov_significant": bool(not (ci_lo <= 0 <= ci_hi)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--models", nargs="+", default=["GLM", "XGBoost", "LightGBM", "RandomForest"],
                        help="Which models to run (default: all four). Use --models GLM for a faster first pass.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    all_models = get_paper_models()
    selected_models = {k: v for k, v in all_models.items() if k in args.models}

    results = {}
    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*70}\nHouse {house}\n{'='*70}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

        # day index for each test row (0..test_days-1), for day-block bootstrap
        test_day_ids = np.arange(len(test_raw)) // 86400

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            for model_name in selected_models:
                model_template = selected_models[model_name]
                print(f"\n    --- {model_name} ---")
                r = evaluate_transitions(model_template, Xtr, ytr, Xte, yte,
                                         test_day_ids, n_boot=args.n_boot)
                print(f"      n_transitions={r['n_transitions']}")
                print(f"      Model top-1={r['model_top1_acc']:.2f}%  top-3={r['model_top3_acc']:.2f}%")
                print(f"      Markov baseline={r['markov_acc']:.2f}%")
                print(f"      Persistence baseline={r['persistence_acc']:.2f}% (should be ~0)")
                sig = "SIGNIFICANT" if r["model_vs_markov_significant"] else "not significant"
                print(f"      Model vs Markov: delta={r['model_vs_markov_delta']:+.2f}pp  "
                      f"95% CI=[{r['model_vs_markov_ci'][0]:+.2f}, {r['model_vs_markov_ci'][1]:+.2f}]  {sig}")
                results[f"{house}_{res_label}_{model_name}"] = r

    out_path = os.path.join(args.out_dir, "transition_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY (averaged across splits, per model)\n{'='*70}")
    from collections import defaultdict as dd
    by_model = dd(list)
    for key, r in results.items():
        model = key.split("_")[-1]
        by_model[model].append(r)
    for model, rs in by_model.items():
        avg_top1 = np.mean([r["model_top1_acc"] for r in rs])
        avg_top3 = np.mean([r["model_top3_acc"] for r in rs])
        avg_markov = np.mean([r["markov_acc"] for r in rs])
        avg_persist = np.mean([r["persistence_acc"] for r in rs])
        n_sig_better = sum(r["model_vs_markov_significant"] and r["model_vs_markov_delta"] > 0 for r in rs)
        n_sig_worse = sum(r["model_vs_markov_significant"] and r["model_vs_markov_delta"] < 0 for r in rs)
        n_ns = len(rs) - n_sig_better - n_sig_worse
        print(f"  {model:<13} top1={avg_top1:6.2f}%  top3={avg_top3:6.2f}%  "
              f"Markov={avg_markov:6.2f}%  persistence={avg_persist:5.2f}%  "
              f"({n_sig_better}/{len(rs)} sig. BETTER than Markov, "
              f"{n_sig_worse}/{len(rs)} sig. WORSE, {n_ns}/{len(rs)} not significant)")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
