#!/usr/bin/env python3
"""
step0_check_environment.py — Run this FIRST. Takes a few seconds.

Verifies all required libraries are installed and that your ARAS data
directories are found with the expected number of day files.

USAGE:
  python step0_check_environment.py --house_a data\\HouseA --house_b data\\HouseB
"""
import argparse
import sys
from pathlib import Path


def check_import(name, pip_name=None):
    pip_name = pip_name or name
    try:
        mod = __import__(name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK]   {name:<15} version {version}")
        return True
    except ImportError:
        print(f"  [MISSING] {name:<15} -> pip install {pip_name} "
              "--trusted-host pypi.org --trusted-host files.pythonhosted.org")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)

    print("\nPython version:", sys.version.split()[0])

    print("\nRequired libraries:")
    ok = True
    ok &= check_import("numpy")
    ok &= check_import("sklearn", "scikit-learn")
    ok &= check_import("matplotlib")
    ok &= check_import("seaborn")

    print("\nOptional libraries (script works without them, but skips that model):")
    check_import("xgboost")
    check_import("lightgbm")

    if not ok:
        print("\n*** Install missing REQUIRED libraries before continuing. ***")

    print("\nData directories:")
    for label, path in [("House A", args.house_a), ("House B", args.house_b)]:
        if path is None:
            print(f"  {label}: not specified (--house_a / --house_b)")
            continue
        p = Path(path)
        if not p.exists():
            print(f"  [MISSING] {label}: {path} does not exist")
            continue
        files = sorted(p.glob("DAY_*.txt")) or sorted(p.glob("day_*.txt")) or sorted(p.glob("*.txt"))
        status = "OK" if len(files) == 30 else "WARNING (expected 30)"
        print(f"  [{status}] {label}: {path} -> {len(files)} day file(s) found")

    print("\n" + "=" * 60)
    print("If everything above says OK, proceed to step1_sanity_check.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
