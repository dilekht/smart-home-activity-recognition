#!/usr/bin/env python3
"""
verify_class_imbalance_claim.py — Resolves the open caveat on Section 3.4.3's
"House A Resident 2 (max/min class ratio = 3332:1)... rarest class (ID 23,
n=286 samples)" claim, which was carried over from the original submission
without fresh re-verification in this session's compute passes.

Computes the ACTUAL class distribution for both residents in both houses,
over the same Days 1-22 training split used throughout the paper, and
reports:
  - max/min class ratio for each house/resident
  - the exact sample count for class ID 23 specifically
  - which resident/house combo has the MOST extreme imbalance (to check
    whether it's really House A R2 as claimed)

This directly answers: is "3332:1, n=286" accurate, and does House A R2
really have the worst imbalance (relevant to the Section 3.4.3 paradox
noted elsewhere: R1 is the one that goes unstable under corrected
features, despite R2 being claimed as more extreme).

USAGE:
  python verify_class_imbalance_claim.py --house_a data\\HouseA --house_b data\\HouseB
"""
import argparse
import numpy as np
from collections import Counter

from common import load_house, ACTIVITY_NAMES


def analyze_split(data, test_days=8, label=""):
    n_test = test_days * 86400
    train = data[:-n_test]
    r1_train = train[:, 20]
    r2_train = train[:, 21]

    results = {}
    for res_label, arr in [("R1", r1_train), ("R2", r2_train)]:
        counts = Counter(arr.tolist())
        max_class = max(counts, key=counts.get)
        min_class = min(counts, key=counts.get)
        max_n, min_n = counts[max_class], counts[min_class]
        ratio = max_n / min_n
        class23_n = counts.get(23, 0)

        print(f"\n  {label} {res_label}:")
        print(f"    Most common class:  ID {max_class} ({ACTIVITY_NAMES.get(max_class,'?')}), n={max_n:,}")
        print(f"    Rarest class:        ID {min_class} ({ACTIVITY_NAMES.get(min_class,'?')}), n={min_n:,}")
        print(f"    Max/min ratio:       {ratio:.0f}:1")
        print(f"    Class ID 23 (Having Tea/Coffee) count: {class23_n:,}"
              + ("  <-- matches paper's n=286 claim? "
                 + ("YES" if class23_n == 286 else "NO") if class23_n else ""))

        results[res_label] = {
            "ratio": ratio, "max_n": max_n, "min_n": min_n,
            "min_class": min_class, "class23_n": class23_n,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()

    all_results = {}
    if args.house_a:
        print(f"{'='*60}\nHouse A\n{'='*60}")
        data, n_days = load_house(args.house_a)
        all_results["A"] = analyze_split(data, args.test_days, "House A")
    if args.house_b:
        print(f"\n{'='*60}\nHouse B\n{'='*60}")
        data, n_days = load_house(args.house_b)
        all_results["B"] = analyze_split(data, args.test_days, "House B")

    print(f"\n{'='*60}\nSUMMARY: verifying Section 3.4.3's claim\n{'='*60}")
    print('Paper claims: "House A Resident 2 (max/min class ratio = 3332:1)... '
          'rarest class (ID 23, n=286 samples)"\n')

    worst = None
    for house, res_data in all_results.items():
        for res, r in res_data.items():
            print(f"  House {house} {res}: ratio={r['ratio']:.0f}:1  "
                  f"rarest_class_n={r['min_n']}  class23_n={r['class23_n']}")
            if worst is None or r["ratio"] > worst[2]:
                worst = (house, res, r["ratio"])

    print(f"\n  Most extreme imbalance found: House {worst[0]} {worst[1]} "
          f"at {worst[2]:.0f}:1")
    if worst[0] == "A" and worst[1] == "R2":
        print("  -> CONFIRMS the paper's claim that House A R2 has the worst imbalance.")
    else:
        print(f"  -> CONTRADICTS the paper's claim -- House A R2 is NOT the most "
              f"extreme; House {worst[0]} {worst[1]} is.")

    a_r2_ratio = all_results.get("A", {}).get("R2", {}).get("ratio")
    if a_r2_ratio:
        if abs(a_r2_ratio - 3332) < 100:
            print(f"\n  House A R2's ratio ({a_r2_ratio:.0f}:1) closely matches the "
                  f"claimed 3332:1 -- claim CONFIRMED.")
        else:
            print(f"\n  House A R2's ratio ({a_r2_ratio:.0f}:1) does NOT match the "
                  f"claimed 3332:1 -- claim NEEDS CORRECTION.")


if __name__ == "__main__":
    main()
