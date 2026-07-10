#!/usr/bin/env python3
"""
step9_paper_reproduction.py — THE MAIN EVENT. Takes 30-60 minutes per run
(GLM with StandardScaler + class_weight='balanced' + LightGBM's 300-tree
config are both slower than our earlier exploratory settings).

Two runs, controlled by --leak_mode / --fill_mode:

  RUN 1 (reproduce Table 7):
    python step9_paper_reproduction.py --house_a data\\HouseA --house_b data\\HouseB \\
        --leak_mode leaky --fill_mode backward --out_dir results --tag original

  RUN 2 (corrected, defensible numbers):
    python step9_paper_reproduction.py --house_a data\\HouseA --house_b data\\HouseB \\
        --leak_mode causal --fill_mode forward --out_dir results --tag corrected

Run 1 uses the paper's exact original methodology (Groups D/E built from
CURRENT activity -- the leakage Reviewer 1 flagged -- and backward-fill at
day boundaries -- the leakage Reviewer 1 also flagged). If this closely
reproduces Table 7 (93.27% GLM avg, 98.93-99.47% ensemble avg), it
CONFIRMS that leakage (not just persistence-dominance) explains the
original near-perfect numbers.

Run 2 uses the corrected causal methodology (matching the fix already
applied in response to Reviewer 1) and the SAME exact hyperparameters.
This produces the numbers for the corrected analysis /
response letter.

USAGE: see the two commands above. Run both, then compare.
"""
import argparse
import json
import os
import time
import numpy as np

from common import load_house, get_episode_ids
from paper_features import build_features_60, get_paper_models
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

# Table 7's original published values (from the round-1 submission PDF)
PAPER_TABLE7 = {
    ("A", "R1", "GLM"): 90.45,  ("A", "R2", "GLM"): 93.03,
    ("B", "R1", "GLM"): 94.57,  ("B", "R2", "GLM"): 95.05,
    ("A", "R1", "XGBoost"): 99.93, ("A", "R2", "XGBoost"): 99.05,
    ("B", "R1", "XGBoost"): 99.25, ("B", "R2", "XGBoost"): 99.43,
    ("A", "R1", "LightGBM"): 98.62, ("A", "R2", "LightGBM"): 98.98,
    ("B", "R1", "LightGBM"): 99.28, ("B", "R2", "LightGBM"): 98.84,
    ("A", "R1", "RandomForest"): 99.83, ("A", "R2", "RandomForest"): 99.55,
    ("B", "R1", "RandomForest"): 98.56, ("B", "R2", "RandomForest"): 99.95,
}


def safe_encode_fit(y_train):
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    return enc


def train_eval_paper(model_template, X_train, y_train, X_test, y_test):
    from sklearn.base import clone

    enc = safe_encode_fit(y_train)
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)
    yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)

    # clone() is the correct universal way to get a fresh, unfitted copy of
    # ANY sklearn estimator (including Pipelines) -- unlike manually
    # rebuilding via __class__(**get_params()), which breaks for Pipeline
    # since its get_params() returns nested step names, not constructor kwargs.
    fresh = clone(model_template)

    try:
        import lightgbm as lgb
        if isinstance(fresh, lgb.LGBMClassifier):
            fresh.set_params(objective="multiclass", num_class=n_classes)
    except ImportError:
        pass

    t0 = time.time()
    fresh.fit(X_train, yt_enc)
    train_time = time.time() - t0

    pred_full = fresh.predict(X_test)
    pred_full = np.clip(np.round(np.asarray(pred_full)).astype(np.int32), 0, n_classes - 1)
    pred_known = pred_full[known_mask]

    correct = int(np.sum(pred_known == yv_enc))
    acc = correct / len(y_test) * 100

    if len(yv_enc) > 0:
        macro_f1 = f1_score(yv_enc, pred_known, average="macro",
                            labels=np.unique(yv_enc), zero_division=0)
    else:
        macro_f1 = 0.0

    return {"acc": acc, "macro_f1": float(macro_f1), "train_time": train_time,
            "n_unknown_test": int((~known_mask).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    parser.add_argument("--leak_mode", choices=["leaky", "causal"], default="causal")
    parser.add_argument("--fill_mode", choices=["backward", "forward"], default="forward")
    parser.add_argument("--tag", default="run",
                        help="Label for this run, used in output filename")
    parser.add_argument("--gpu", action="store_true",
                        help="Request GPU for XGBoost/LightGBM (GLM/RandomForest "
                             "stay CPU-only regardless -- sklearn has no GPU "
                             "backend for these). Also requires GPU enabled at "
                             "the platform level (e.g. Kaggle Notebook Settings "
                             "-> Accelerator -> GPU).")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{'='*70}\nRUN: leak_mode={args.leak_mode}  fill_mode={args.fill_mode}  "
          f"tag={args.tag}\n{'='*70}")
    if args.leak_mode == "leaky":
        print("WARNING: leaky mode intentionally replicates the ORIGINAL "
              "submission's target leakage (Groups D/E use current activity). "
              "This is for DIAGNOSTIC reproduction of Table 7 only -- "
              "these numbers should NOT be used in the corrected analysis.\n")

    results = {}

    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        print("Building 60-feature matrices...")
        Xtr, r1tr, r2tr, names = build_features_60(
            train_raw, leak_mode=args.leak_mode, fill_mode=args.fill_mode,
            day_offset=0)
        Xte, r1te, r2te, _ = build_features_60(
            test_raw, leak_mode=args.leak_mode, fill_mode=args.fill_mode,
            day_offset=(len(train_raw) // 86400))
        print(f"  Train: {Xtr.shape}  Test: {Xte.shape}")

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            models_to_run = get_paper_models(use_gpu=args.gpu)
            if args.leak_mode == "leaky":
                # Historical-fidelity override: get_paper_models() now
                # defaults to the RESOLVED LightGBM config (see
                # paper_features.py), which did not exist at round-1
                # submission time. Reproducing round-1's ORIGINAL numbers
                # requires round-1's ORIGINAL LightGBM hyperparameters
                # (n_estimators=300, learning_rate=0.05), not our later
                # fix -- otherwise this mode silently stops testing what
                # it claims to test (whether the leaky pipeline explains
                # the originally-reported numbers).
                try:
                    import lightgbm as lgb
                    orig_kwargs = dict(
                        n_estimators=300, max_depth=15, num_leaves=127,
                        learning_rate=0.05, class_weight="balanced",
                        min_child_samples=5, n_jobs=-1, random_state=42,
                        verbose=-1)
                    if args.gpu:
                        orig_kwargs["device"] = "gpu"
                    models_to_run["LightGBM"] = lgb.LGBMClassifier(**orig_kwargs)
                except ImportError:
                    pass
            for model_name, model in models_to_run.items():
                r = train_eval_paper(model, Xtr, ytr, Xte, yte)
                paper_v = PAPER_TABLE7.get((house, res_label, model_name))
                diff_str = ""
                if paper_v is not None:
                    delta = r["acc"] - paper_v
                    diff_str = f"  (paper={paper_v:.2f}%, delta={delta:+.2f})"
                print(f"    [{model_name:<13}] acc={r['acc']:.2f}%  "
                      f"macro_f1={r['macro_f1']:.3f}  "
                      f"train={r['train_time']:.0f}s{diff_str}")
                results[f"{house}_{res_label}_{model_name}"] = r

    out_path = os.path.join(args.out_dir, f"table7_reproduction_{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Saved to {out_path}")
    if results:
        avg_by_model = {}
        for m in ["GLM", "XGBoost", "LightGBM", "RandomForest"]:
            vals = [v["acc"] for k, v in results.items() if k.endswith(f"_{m}")]
            if vals:
                avg_by_model[m] = np.mean(vals)
        print("\nAverage accuracy by model (this run):")
        for m, v in avg_by_model.items():
            paper_avg = {"GLM": 93.27, "XGBoost": 99.41,
                        "LightGBM": 98.93, "RandomForest": 99.47}.get(m)
            print(f"  {m:<13} {v:.2f}%  (paper Table 7 avg: {paper_avg}%)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
