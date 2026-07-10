#!/usr/bin/env python3
"""
step24_confusion_matrix_rare_classes.py — Extracts the actual confusion
matrix for GLM on House A Resident 1 (matching Figure 6), focusing on the
four F1=0 classes (Exercise, Laundry, Having Tea/Coffee, Napping). Tests
directly whether Napping is actually confused with Sleeping, as the
original analysis currently only hypothesizes ("which may explain its
confusion") without evidence -- a reviewer correctly asked for this to be
substantiated.

USAGE:
  python step24_confusion_matrix_rare_classes.py --house_a data\\HouseA --out_dir results
"""
import argparse
import json
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
from sklearn.base import clone

from common import load_house, ACTIVITY_NAMES
from paper_features import get_paper_models
from paper_eval_common import build_features_for_range

F1_ZERO_CLASSES = [26, 19, 23, 16]  # Exercise, Laundry, Having Tea/Coffee, Napping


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

    glm = get_paper_models()["GLM"]
    model = clone(glm)

    enc = LabelEncoder()
    enc.fit(np.unique(r1tr))
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(r1tr).astype(np.int32)
    known_mask = np.isin(r1te, enc.classes_)
    yv_enc = enc.transform(r1te[known_mask]).astype(np.int32)

    print("Fitting GLM (same model as Table 7 / Figure 6)...")
    model.fit(Xtr, yt_enc)
    pred_full = model.predict(Xte)
    pred_full = np.clip(np.round(pred_full).astype(np.int32), 0, n_classes - 1)
    pred_known = pred_full[known_mask]

    cm = confusion_matrix(yv_enc, pred_known, labels=np.arange(n_classes))
    class_labels = enc.classes_  # original activity IDs, in row/col order of cm

    results = {}
    print(f"\n{'='*70}\nConfusion analysis for the four F1=0 classes\n{'='*70}")
    for act_id in F1_ZERO_CLASSES:
        act_name = ACTIVITY_NAMES.get(act_id, f"ID{act_id}")
        if act_id not in class_labels:
            print(f"\n{act_name} (ID {act_id}): not present in test set")
            continue
        row_idx = list(class_labels).index(act_id)
        row = cm[row_idx]
        total = row.sum()
        if total == 0:
            print(f"\n{act_name} (ID {act_id}): zero test samples")
            continue

        # top misclassification targets (excluding correct predictions on diagonal)
        order = np.argsort(-row)
        print(f"\n{act_name} (ID {act_id}): {total} true test samples")
        top_confusions = []
        for idx in order[:5]:
            if row[idx] == 0:
                continue
            pred_act_id = class_labels[idx]
            pred_name = ACTIVITY_NAMES.get(pred_act_id, f"ID{pred_act_id}")
            pct = 100 * row[idx] / total
            marker = " (CORRECT, but F1=0 means precision=0 too -- see note)" if pred_act_id == act_id else ""
            print(f"    Predicted as {pred_name:<25} {row[idx]:>5} times ({pct:.1f}%){marker}")
            top_confusions.append({"predicted_as": pred_name, "predicted_id": int(pred_act_id),
                                   "count": int(row[idx]), "pct": pct})
        results[act_name] = {"true_id": act_id, "total_samples": int(total),
                             "top_confusions": top_confusions}

    # Specifically verify/refute the Napping-confused-with-Sleeping hypothesis
    print(f"\n{'='*70}\nDirect test: is Napping (ID 16) confused with Sleeping (ID 11)?\n{'='*70}")
    if 16 in class_labels:
        row_idx = list(class_labels).index(16)
        if 11 in class_labels:
            col_idx = list(class_labels).index(11)
            napping_to_sleeping = cm[row_idx, col_idx]
            napping_total = cm[row_idx].sum()
            pct = 100 * napping_to_sleeping / napping_total if napping_total > 0 else 0
            print(f"  Napping samples predicted as Sleeping: {napping_to_sleeping}/{napping_total} ({pct:.1f}%)")
            if pct > 50:
                print("  -> CONFIRMS the hypothesis: Napping is predominantly confused with Sleeping.")
            elif pct > 20:
                print("  -> PARTIALLY supports the hypothesis: some but not majority confusion with Sleeping.")
            else:
                print("  -> DOES NOT support the hypothesis: Napping is not primarily confused with Sleeping; "
                      "see the top-confusions list above for what it's actually predicted as.")

    out_path = os.path.join(args.out_dir, "confusion_matrix_rare_classes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
