#!/usr/bin/env python3
"""
step3c_glm_regularization_sweep.py — Run this after step3b confirms the
bounding pattern (raw undershoots paper, one-hot overshoots paper).

HYPOTHESIS: the original GLM used one-hot (or similarly expressive)
categorical lag encoding, but with STRONGER L2 regularization (smaller C)
than our default C=1.0, which prevented it from fully memorizing the
persistence lookup table the way our C=1.0 one-hot run did (99.9% -- an
overshoot past the paper's 90.4%). A specific C value should land close
to the paper's number.

This sweeps C on House A, Resident 1 ONLY first (cheapest signal -- if
one resident confirms the hypothesis, R2 almost certainly will too, and
can be run as a confirmation afterward with a single value of C instead
of a full sweep).

For SPEED during the exploratory sweep, this uses fewer solver iterations
(max_iter=300 vs the usual 1000) and a looser tolerance -- strongly
regularized problems are typically well-conditioned and converge fast, so
this mainly affects the weakly-regularized (large C) end, which we
already have a reliable anchor for from step3b's full-precision C=1.0 run
(99.92%). Once the sweep identifies a promising C, re-run JUST that value
at full precision to confirm (see the printed suggestion at the end).

USAGE:
  python step3c_glm_regularization_sweep.py --cache_dir cache --out_dir results
"""
import argparse
import json
import os
import time
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

from common import safe_encode_fit, safe_encode_test

PAPER_GLM = {"R1": 90.4, "R2": 93.0}
C_VALUES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def fit_and_score(C, Xtr, ytr, Xte, yte, max_iter, tol):
    enc = safe_encode_fit(ytr)
    yt_enc = enc.transform(ytr).astype(np.int32)
    known_mask, yv_enc = safe_encode_test(enc, yte)

    model = LogisticRegression(
        max_iter=max_iter, C=C, solver="saga", tol=tol,
        n_jobs=-1, random_state=42)
    t0 = time.time()
    model.fit(Xtr, yt_enc)
    train_time = time.time() - t0

    pred = model.predict(Xte)
    pred = np.clip(np.round(pred).astype(np.int32), 0, len(enc.classes_) - 1)
    correct = np.sum(pred[known_mask] == yv_enc)
    acc = correct / len(yte) * 100
    return acc, train_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--resident", default="R1", choices=["R1", "R2"])
    parser.add_argument("--max_iter", type=int, default=300,
                        help="Reduced for speed during the sweep (default 300)")
    parser.add_argument("--confirm_C", type=float, default=None,
                        help="If set, skip the sweep and just run ONE full-precision "
                             "fit at this C value (max_iter=1000, tol=1e-4)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.cache_dir, "houseA_persecond.npz")
    d = np.load(cache_path, allow_pickle=True)
    X, r1, r2 = d["X"], d["r1"], d["r2"]
    names = list(d["names"])
    n_test = args.test_days * 86400
    Xtr_full, Xte_full = X[:-n_test], X[-n_test:]
    y = r1 if args.resident == "R1" else r2
    ytr, yte = y[:-n_test], y[-n_test:]

    lag_idx = [i for i, n in enumerate(names) if n.startswith("R1_lag_") or n.startswith("R2_lag_")]
    other_idx = [i for i in range(len(names)) if i not in lag_idx]

    print("One-hot encoding lag columns...")
    enc_oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xtr_lag_oh = enc_oh.fit_transform(Xtr_full[:, lag_idx])
    Xte_lag_oh = enc_oh.transform(Xte_full[:, lag_idx])
    Xtr_oh = np.hstack([Xtr_full[:, other_idx], Xtr_lag_oh]).astype(np.float32)
    Xte_oh = np.hstack([Xte_full[:, other_idx], Xte_lag_oh]).astype(np.float32)
    print(f"Feature matrix: {Xtr_oh.shape}\n")

    if args.confirm_C is not None:
        print(f"CONFIRMATION RUN: C={args.confirm_C}, max_iter=1000, tol=1e-4 "
              f"(full precision)")
        acc, t = fit_and_score(args.confirm_C, Xtr_oh, ytr, Xte_oh, yte,
                               max_iter=1000, tol=1e-4)
        paper_v = PAPER_GLM[args.resident]
        print(f"  {args.resident}: acc={acc:.2f}%  (paper={paper_v}%, "
              f"delta={acc-paper_v:+.2f})  train={t:.0f}s")
        return

    print(f"SWEEP: {args.resident}, C in {C_VALUES}, max_iter={args.max_iter} "
          f"(reduced for speed)\n")
    results = {}
    paper_v = PAPER_GLM[args.resident]
    best_C, best_diff = None, 1e9

    for C in C_VALUES:
        acc, t = fit_and_score(C, Xtr_oh, ytr, Xte_oh, yte,
                               max_iter=args.max_iter, tol=1e-3)
        delta = acc - paper_v
        print(f"  C={C:<8} acc={acc:.2f}%  (paper={paper_v}%, delta={delta:+.2f})  "
              f"train={t:.0f}s")
        results[C] = {"acc": acc, "train_time": t}
        if abs(delta) < best_diff:
            best_diff = abs(delta)
            best_C = C

    out_path = os.path.join(args.out_dir, f"glm_reg_sweep_{args.resident}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to {out_path}")
    print(f"\nClosest match: C={best_C} (delta={best_diff:.2f}pp)")
    print(f"\nTo confirm at full precision, run:")
    print(f"  py step3c_glm_regularization_sweep.py --cache_dir {args.cache_dir} "
          f"--resident {args.resident} --confirm_C {best_C}")


if __name__ == "__main__":
    main()
