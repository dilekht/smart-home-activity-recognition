#!/usr/bin/env python3
"""
paper_eval_common.py — Shared helpers for the four remaining verification
scripts (ablation, lag-sensitivity, temporal CV, per-class F1). Single
source of truth so the encoding/scoring logic isn't copy-pasted four times.
"""
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.base import clone
from sklearn.metrics import f1_score


def build_features_for_range(data, start_day_offset, leak_mode="causal",
                             fill_mode="forward", lag_k=5):
    """Thin wrapper so callers don't need to import paper_features directly
    for the common case."""
    from paper_features import build_features_60
    return build_features_60(data, leak_mode=leak_mode, fill_mode=fill_mode,
                             day_offset=start_day_offset, lag_k=lag_k)


def train_eval_glm(glm_template, X_train, y_train, X_test, y_test,
                   return_predictions=False):
    """
    Fits a fresh clone of glm_template (expected: the paper's exact GLM
    Pipeline from paper_features.get_paper_models()). Encodes on train
    classes only (contiguous by construction); test rows with unseen
    classes are excluded from scoring (a model cannot predict a class it
    never saw).

    Returns dict with acc, macro_f1, per_class_f1 (dict: orig_label->f1),
    and optionally the raw correct/incorrect indicator array (for
    bootstrap) and per-row predictions in original label space.
    """
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)
    yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)

    model = clone(glm_template)
    model.fit(X_train, yt_enc)

    pred_full = model.predict(X_test)
    pred_full = np.clip(np.round(pred_full).astype(np.int32), 0, len(enc.classes_) - 1)
    pred_known = pred_full[known_mask]

    correct_indicator = np.zeros(len(y_test), dtype=bool)
    correct_indicator[known_mask] = (pred_known == yv_enc)
    # unknown-class rows count as incorrect (already False by initialization)

    acc = correct_indicator.mean() * 100
    macro_f1 = f1_score(yv_enc, pred_known, average="macro",
                        labels=np.unique(yv_enc), zero_division=0) if len(yv_enc) else 0.0
    per_class_scores = f1_score(yv_enc, pred_known, average=None,
                                labels=np.unique(yv_enc), zero_division=0) if len(yv_enc) else []
    per_class_f1 = {int(enc.inverse_transform([c])[0]): float(s)
                    for c, s in zip(np.unique(yv_enc), per_class_scores)} if len(yv_enc) else {}

    result = {"acc": acc, "macro_f1": float(macro_f1), "per_class_f1": per_class_f1}
    if return_predictions:
        result["correct_indicator"] = correct_indicator
        result["known_mask"] = known_mask
    return result


def day_block_bootstrap_delta(correct_a, correct_b, n_days, n_boot=2000, seed=0):
    """
    Computes a bootstrap CI for the accuracy DELTA (a - b) between two
    per-row correct/incorrect indicator arrays, resampling by DAY BLOCKS
    (not individual rows) to respect temporal autocorrelation -- a naive
    per-row paired t-test treats ~86,400 highly-correlated per-second
    predictions as independent samples, producing badly overconfident
    p-values. Resampling whole days is the correct unit here.

    correct_a, correct_b: boolean arrays, same length, covering the same
        (test) rows in order. n_days: number of days these arrays span
        (rows assumed evenly split into n_days contiguous blocks).

    Returns: (mean_delta, ci_lower, ci_upper) in percentage points.
    """
    rng = np.random.default_rng(seed)
    n = len(correct_a)
    day_len = n // n_days
    # per-day accuracy for each configuration
    day_acc_a = np.array([correct_a[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_acc_b = np.array([correct_b[i*day_len:(i+1)*day_len].mean() for i in range(n_days)])
    day_deltas = (day_acc_a - day_acc_b) * 100

    boot_means = np.zeros(n_boot)
    for i in range(n_boot):
        sample_idx = rng.integers(0, n_days, size=n_days)
        boot_means[i] = day_deltas[sample_idx].mean()

    mean_delta = day_deltas.mean()
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])
    return mean_delta, ci_lower, ci_upper
