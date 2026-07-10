#!/usr/bin/env python3
"""
step21_macro_f1_all_splits.py — Extends Table 7 with macro-F1 (currently
only reported for one cell, in Figure 6) across all 16 model/house/resident
combinations, addressing a reviewer's point that weighted-F1/accuracy alone
can mask poor minority-class performance.

USAGE:
  python step21_macro_f1_all_splits.py --house_a data\\HouseA --house_b data\\HouseB --out_dir results
"""
import argparse
import json
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.base import clone

from common import load_house
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range


def evaluate_full(model_template, X_train, y_train, X_test, y_test):
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask = np.isin(y_test, enc.classes_)
    yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)

    params = model_template.get_params()
    try:
        import lightgbm as lgb
        if isinstance(model_template, lgb.LGBMClassifier):
            params["objective"] = "multiclass"
            params["num_class"] = n_classes
    except ImportError:
        pass
    fresh = clone(model_template) if not hasattr(model_template, "named_steps") else clone(model_template)

    fresh.fit(X_train, yt_enc)
    pred_full = fresh.predict(X_test)
    pred_full = np.clip(np.round(np.asarray(pred_full)).astype(np.int32), 0, n_classes - 1)
    pred_known = pred_full[known_mask]

    correct = np.sum(pred_known == yv_enc)
    acc = correct / len(y_test) * 100
    macro_f1 = f1_score(yv_enc, pred_known, average="macro", labels=np.unique(yv_enc), zero_division=0)
    weighted_f1 = f1_score(yv_enc, pred_known, average="weighted", labels=np.unique(yv_enc), zero_division=0)
    macro_prec = precision_score(yv_enc, pred_known, average="macro", labels=np.unique(yv_enc), zero_division=0)
    macro_rec = recall_score(yv_enc, pred_known, average="macro", labels=np.unique(yv_enc), zero_division=0)

    return {
        "acc": acc, "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_prec), "macro_recall": float(macro_rec),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_a", default=None)
    parser.add_argument("--house_b", default=None)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--test_days", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    for house, directory in [("A", args.house_a), ("B", args.house_b)]:
        if not directory:
            continue
        print(f"\n{'='*60}\nHouse {house}\n{'='*60}")
        data, n_days = load_house(directory)
        n_test = args.test_days * 86400
        train_raw, test_raw = data[:-n_test], data[-n_test:]

        Xtr, r1tr, r2tr, names = build_features_for_range(train_raw, 0)
        Xte, r1te, r2te, _ = build_features_for_range(test_raw, len(train_raw) // 86400)

        for res_label, ytr, yte in [("R1", r1tr, r1te), ("R2", r2tr, r2te)]:
            print(f"\n  Resident {res_label}")
            for model_name, model in get_paper_models().items():
                r = evaluate_full(model, Xtr, ytr, Xte, yte)
                print(f"    [{model_name:<13}] acc={r['acc']:.2f}%  "
                      f"macro-F1={r['macro_f1']:.3f}  weighted-F1={r['weighted_f1']:.3f}  "
                      f"macro-P={r['macro_precision']:.3f}  macro-R={r['macro_recall']:.3f}")
                results[f"{house}_{res_label}_{model_name}"] = r

    out_path = os.path.join(args.out_dir, "macro_f1_all_splits.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY TABLE (macro-F1 by model, averaged across splits)\n{'='*70}")
    from collections import defaultdict
    by_model = defaultdict(list)
    for key, r in results.items():
        model = key.split("_")[-1]
        by_model[model].append(r["macro_f1"])
    for model, vals in by_model.items():
        print(f"  {model:<13} avg macro-F1={np.mean(vals):.3f}  (n={len(vals)} splits)")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
