#!/usr/bin/env python3
"""
step26_inference_latency.py — Measures per-prediction inference latency
for all four models, addressing a reviewer point that the paper reports
training time but not the inference latency that actually matters for a
responsive smart-home deployment.

Trains each model once (House A, Resident 1, corrected causal features,
using LightGBM's resolved stable config), then measures wall-clock time
to produce a SINGLE prediction, repeated many times to get a stable
estimate, both for a single row and for realistic small batches.

USAGE:
  python step26_inference_latency.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import time
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.base import clone

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range


def measure_latency(model, X_test, n_single=1000, n_batch=100, batch_size=32):
    """Returns (single_row_ms_mean, single_row_ms_std, batch_ms_mean, per_row_in_batch_ms).

    IMPORTANT: forces n_jobs=1 on the already-fitted model before timing.
    All four models in this project are configured with n_jobs=-1 for fast
    TRAINING, but that same setting is actively harmful for single-row
    INFERENCE timing: sklearn/XGBoost/LightGBM's parallel backends spin up
    a fresh thread/process pool on every predict() call, so timing 1000+
    single-row predictions in a loop mostly measures thread-pool creation
    overhead, not the model's actual prediction cost -- and can hang or
    crawl for many minutes on Windows, where thread/process creation is
    much heavier than on Linux. Setting n_jobs=1 post-fit (no refit
    needed) is both the fix for this bug AND the scientifically correct
    choice: it reflects the resource-constrained edge/IoT deployment this
    section is about, which would not have many cores to parallelize
    across regardless.
    """
    try:
        model.set_params(n_jobs=1)
    except Exception:
        try:
            model.n_jobs = 1
        except Exception:
            pass  # model has no n_jobs (e.g. plain LogisticRegression without one)
    # GLM is a Pipeline(StandardScaler, LogisticRegression) -- reach into the classifier step too
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            try:
                step.set_params(n_jobs=1)
            except Exception:
                pass

    # warm-up (JIT/cache effects, especially relevant for tree ensembles)
    for _ in range(10):
        model.predict(X_test[:1])

    single_times = []
    for i in range(n_single):
        row = X_test[i % len(X_test): i % len(X_test) + 1]
        t0 = time.perf_counter()
        model.predict(row)
        single_times.append((time.perf_counter() - t0) * 1000)  # ms

    batch_times = []
    for i in range(n_batch):
        start = (i * batch_size) % max(1, len(X_test) - batch_size)
        batch = X_test[start:start + batch_size]
        if len(batch) < batch_size:
            continue
        t0 = time.perf_counter()
        model.predict(batch)
        batch_times.append((time.perf_counter() - t0) * 1000)

    return {
        "single_row_ms_mean": float(np.mean(single_times)),
        "single_row_ms_std": float(np.std(single_times)),
        "single_row_ms_p95": float(np.percentile(single_times, 95)),
        "batch32_ms_mean": float(np.mean(batch_times)) if batch_times else None,
        "batch32_per_row_ms": float(np.mean(batch_times) / batch_size) if batch_times else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data, n_days = load_house(args.house_a)
    n_test = args.test_days * 86400
    train_raw, test_raw = data[:-n_test], data[-n_test:]

    print("Building corrected causal features (House A, R1)...")
    Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
    Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

    enc = LabelEncoder()
    enc.fit(np.unique(r1tr))
    yt_enc = enc.transform(r1tr).astype(np.int32)

    results = {}
    for model_name, model_template in get_paper_models().items():
        print(f"\n--- {model_name} ---")
        model = clone(model_template)
        t0 = time.time()
        model.fit(Xtr, yt_enc)
        train_time = time.time() - t0
        print(f"  Trained in {train_time:.1f}s")

        latency = measure_latency(model, Xte)
        print(f"  Single-row latency: {latency['single_row_ms_mean']:.3f}ms "
              f"(std={latency['single_row_ms_std']:.3f}ms, "
              f"p95={latency['single_row_ms_p95']:.3f}ms)")
        print(f"  Batch-of-32 latency: {latency['batch32_ms_mean']:.3f}ms total "
              f"({latency['batch32_per_row_ms']:.4f}ms/row)")
        results[model_name] = {**latency, "train_time_s": train_time}

    out_path = os.path.join(args.out_dir, "inference_latency.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY (single-row inference latency)\n{'='*70}")
    for name, r in results.items():
        print(f"  {name:<13} {r['single_row_ms_mean']:8.3f}ms  "
              f"(p95={r['single_row_ms_p95']:.3f}ms)")
    print(f"\nSaved to {out_path}")
    print("\nNote: measured on this machine's hardware -- report your CPU/RAM")
    print("specs alongside these numbers in the paper, since absolute latency")
    print("is hardware-dependent (relative ordering between models is more robust).")


if __name__ == "__main__":
    main()
