#!/usr/bin/env python3
"""
step1_sanity_check.py — Run this SECOND. Takes under a minute.

Loads just a few days of House A data (fast) to verify:
  - files parse correctly
  - episode segmentation looks sane (reasonable episode counts/durations)
  - feature engineering runs without error in both modes
  - a quick model can beat random chance (using a proper multi-day split,
    NOT a single-day split, so all activity classes appear in both halves)

This is a FAST smoke test. It does NOT try to reproduce paper accuracy
numbers (that needs the full 30-day temporal split — see step3).

USAGE:
  python step1_sanity_check.py --house_a data\\HouseA --n_days 5
"""
import argparse
import numpy as np

from common import (
    load_house, temporal_split, build_features, get_episode_ids,
    get_episode_labels, get_models, train_eval, ACTIVITY_NAMES,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True)
    parser.add_argument("--n_days", type=int, default=5,
                        help="Number of days to load for this quick check (default 5)")
    args = parser.parse_args()

    print("=" * 60)
    print(f"STEP 1: SANITY CHECK ({args.n_days} days of House A)")
    print("=" * 60)

    data, n_loaded = load_house(args.house_a, max_days=args.n_days)
    print(f"\nRows: {data.shape[0]:,}  |  Days: {n_loaded}")

    # --- Episode statistics ---
    print("\n--- Episode segmentation (Resident 1) ---")
    r1 = data[:, 20]
    ep_ids = get_episode_ids(r1)
    ep_labels = get_episode_labels(r1, ep_ids)
    n_episodes = ep_ids[-1] + 1
    durations = np.bincount(ep_ids)
    print(f"  Total episodes: {n_episodes}")
    print(f"  Mean duration: {durations.mean():.1f}s  "
          f"median: {np.median(durations):.1f}s  "
          f"min: {durations.min()}s  max: {durations.max()}s")
    print(f"  Episodes shorter than 5s: {(durations < 5).sum()} "
          f"({100*(durations<5).mean():.1f}%)")

    print("\n  Most common activities by episode count:")
    vals, counts = np.unique(ep_labels, return_counts=True)
    order = np.argsort(-counts)
    for i in order[:8]:
        name = ACTIVITY_NAMES.get(int(vals[i]), f"code{vals[i]}")
        print(f"    {name:<25} {counts[i]:>4} episodes")

    # --- Feature engineering smoke test ---
    print("\n--- Feature engineering ---")
    for mode in ["persecond", "episode"]:
        X, r1_out, r2_out, names = build_features(data, mode=mode, lag_param=5, n_lag=5)
        n_nan = np.isnan(X).sum()
        print(f"  [{mode}] X shape={X.shape}  NaNs={n_nan}  "
              f"feature names ok={len(names)==X.shape[1]}")
        assert n_nan == 0, f"NaNs found in {mode} mode!"

    # --- Quick model check on a PROPER multi-day split ---
    if n_loaded < 2:
        print("\n(Skipping model check: need at least 2 days for a meaningful split)")
    else:
        print(f"\n--- Quick model check (train on first {n_loaded-1} day(s), "
              f"test on last day) ---")
        train, test = temporal_split(data, test_days=1)
        for mode in ["episode"]:
            Xtr, r1tr, r2tr, _ = build_features(train, mode=mode, lag_param=5, n_lag=5)
            Xte, r1te, r2te, _ = build_features(test, mode=mode, lag_param=5, n_lag=5)
            models = get_models()
            print(f"  Mode={mode}")
            for name, m in models.items():
                r = train_eval(m, Xtr, r1tr, Xte, r1te)
                flag = "" if r["acc"] > 20 else "  <-- LOW, check data/features"
                print(f"    [{name}] acc={r['acc']:.1f}%  "
                      f"unknown_test_rows={r['n_unknown_test']}/{len(r1te)}{flag}")

    print("\n" + "=" * 60)
    print("If episode counts/durations look reasonable (activities lasting")
    print("minutes, not constant 1-second flickering) and models score well")
    print("above chance, proceed to step2_build_features_cache.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
