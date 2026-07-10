#!/usr/bin/env python3
"""
step2_build_features_cache.py — Run this THIRD. Takes a few minutes
(pure feature engineering, no model training yet).

Loads the FULL 30-day data for House A and/or House B, builds feature
matrices in BOTH lag modes ('persecond' and 'episode'), and caches
everything to compressed .npz files so later steps (training, ablation,
lag sensitivity, CV) can load instantly instead of rebuilding features
every time.

USAGE:
  python step2_build_features_cache.py --house_a data\\HouseA --house_b data\\HouseB --out_dir cache
"""
import argparse
import os
import numpy as np

from common import load_house, build_features


def process_house(directory, house_label, out_dir):
    print(f"\n{'='*60}\nHouse {house_label}\n{'='*60}")
    data, n_days = load_house(directory)
    if n_days != 30:
        print(f"  WARNING: expected 30 days, got {n_days}. Proceeding anyway.")

    for mode in ["persecond", "episode"]:
        print(f"\n  Building features (mode={mode}, lag_param=5)...")
        X, r1, r2, names = build_features(data, mode=mode, lag_param=5, n_lag=5)
        out_path = os.path.join(out_dir, f"house{house_label}_{mode}.npz")
        np.savez_compressed(
            out_path, X=X, r1=r1, r2=r2,
            names=np.array(names, dtype=object), n_days=n_days,
        )
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"  Saved {out_path}  ({size_mb:.1f} MB, X shape={X.shape})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="cache")
    args = parser.parse_args()

    if not args.house_a and not args.house_b:
        print("ERROR: supply --house_a and/or --house_b")
        return

    os.makedirs(args.out_dir, exist_ok=True)

    if args.house_a:
        process_house(args.house_a, "A", args.out_dir)
    if args.house_b:
        process_house(args.house_b, "B", args.out_dir)

    print(f"\n{'='*60}")
    print(f"Done. Cached feature files are in: {args.out_dir}/")
    print("Proceed to step3_train_core_models.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
