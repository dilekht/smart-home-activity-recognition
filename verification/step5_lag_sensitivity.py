#!/usr/bin/env python3
"""
step5_lag_sensitivity.py — Run this SIXTH. Takes 10-20 minutes.

THE KEY DIAGNOSTIC SCRIPT. The paper's Fig.4 shows accuracy is nearly FLAT
(93.27-93.54%) across lag window k = 1, 5, 30, 60, 300 seconds. Our first
verification attempt used literal per-second lag offsets and got a
DEGRADING curve (93%->70% as k grows), which doesn't match the paper.

This script tests TWO hypotheses for what "Lag Window Size k (seconds)"
in the paper's Fig.4 x-axis actually controls, by rebuilding features
from raw data at each k and training GLM on House A Resident 1:

  Hypothesis 1 ("persecond"): k = literal number of seconds to look back,
      i.e. R1_lag_i = activity value AT EXACTLY t-i seconds, for i=1..k.
      (This is what we tried first; expected to degrade with k.)

  Hypothesis 2 ("episode"): k = a debounce/denoising window (minimum
      episode duration in seconds) used when segmenting the activity
      sequence into episodes; R1_lag_1..R1_lag_5 are always the
      PREVIOUS 5 EPISODES regardless of k, so changing k only changes
      segmentation, not lag depth. Since real activities last minutes,
      k in the 1-300s range barely changes segmentation, predicting a
      FLAT curve -- consistent with the paper.

Whichever hypothesis produces a flat curve close to the paper's ~93%
is the empirically supported explanation for the paper's feature design.

USAGE:
  python step5_lag_sensitivity.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import numpy as np

from common import load_house, temporal_split, build_features, get_models, train_eval

K_VALUES = [1, 5, 30, 60, 300]
PAPER_VALUES = {1: 93.36, 5: 93.27, 30: 93.54, 60: 93.35, 300: 93.28}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", required=True,
                        help="Path to raw House A day files (this script rebuilds "
                             "features from scratch at each k, so it needs raw data, "
                             "not the step2 cache)")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading raw House A data (once)...")
    data, n_days = load_house(args.house_a)
    train_raw, test_raw = temporal_split(data, test_days=args.test_days)

    glm_template = get_models()["GLM"]
    results = {"persecond": {}, "episode": {}}

    for mode in ["persecond", "episode"]:
        print(f"\n{'='*60}\nMode: {mode}\n{'='*60}")
        for k in K_VALUES:
            Xtr, r1tr, r2tr, _ = build_features(train_raw, mode=mode, lag_param=k, n_lag=5)
            Xte, r1te, r2te, _ = build_features(test_raw, mode=mode, lag_param=k, n_lag=5)
            r = train_eval(glm_template, Xtr, r1tr, Xte, r1te)
            paper_v = PAPER_VALUES[k]
            print(f"  k={k:<4} acc={r['acc']:.2f}%  "
                  f"(paper={paper_v:.2f}%, delta={r['acc']-paper_v:+.2f})")
            results[mode][k] = r["acc"]

    out_path = os.path.join(args.out_dir, "lag_sensitivity_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY: which mode better matches the paper's flat curve?")
    print(f"{'='*60}")
    for mode in ["persecond", "episode"]:
        vals = [results[mode][k] for k in K_VALUES]
        spread = max(vals) - min(vals)
        avg_abs_delta = np.mean([abs(results[mode][k] - PAPER_VALUES[k]) for k in K_VALUES])
        print(f"  {mode:<12}  range={spread:.2f}pp  avg |delta| vs paper={avg_abs_delta:.2f}pp")

    print(f"\nSaved to {out_path}")
    print("A near-flat curve (small 'range') with small 'avg |delta|' is the")
    print("mode most consistent with the paper's original feature engineering.")
    print("Proceed to step6_temporal_cv.py")


if __name__ == "__main__":
    main()
