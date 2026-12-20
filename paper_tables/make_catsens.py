"""Table of the categorical-representation sensitivity (raw integer codes vs one-hot activity codes) for the tree models.
Usage: python make_catsens.py results/categorical_sensitivity.json OUT_DIR"""
import json, sys, os
import numpy as np
R = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
MS = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "RandomForest": "RF"}
SN = {("A", "R1"): "A / R1", ("A", "R2"): "A / R2", ("B", "R1"): "B / R1", ("B", "R2"): "B / R2"}
rows_a, rows_t, facts = [], [], {}
def tp(t, k): return 100 * np.sum(t[k]) / np.sum(t["per_day_n"])
for m in MS:
    if not all(f"{h}_{m}_{v}_s42" in R for h in "AB" for v in ("raw_integer", "onehot")): continue
    for h in "AB":
        for r in ("R1", "R2"):
            a, b = R[f"{h}_{m}_raw_integer_s42"][r], R[f"{h}_{m}_onehot_s42"][r]
            ta, tb = a["transition"], b["transition"]
            rows_a.append(f"{MS[m]} & {SN[(h, r)]} & {a['accuracy']:.2f} & {b['accuracy']:.2f} & {a['persistence_accuracy']:.2f} & {a['macro_f1']:.3f} & {b['macro_f1']:.3f} \\\\")
            rows_t.append(f"{MS[m]} & {SN[(h, r)]} & {tp(ta,'model_top1'):.1f} & {tp(tb,'model_top1'):.1f} & {tp(ta,'markov_top1'):.1f} & {tp(ta,'model_top3'):.1f} & {tp(tb,'model_top3'):.1f} & {tp(ta,'markov_top3'):.1f} \\\\")
            facts[f"{m}_{h}_{r}"] = dict(acc_raw=a["accuracy"], acc_oh=b["accuracy"], pers=a["persistence_accuracy"], f1_raw=a["macro_f1"], f1_oh=b["macro_f1"],
                top1_raw=tp(ta, "model_top1"), top1_oh=tp(tb, "model_top1"), mk1=tp(ta, "markov_top1"), top3_raw=tp(ta, "model_top3"), top3_oh=tp(tb, "model_top3"), mk3=tp(ta, "markov_top3"))
def blk(rows):
    out = []
    for i, r in enumerate(rows): out.append(r + ("\n\\midrule" if i % 4 == 3 and i < len(rows) - 1 else ""))
    return "\n".join(out)
open(f"{OUT}/tab_catsens_acc.tex", "w").write("\\begin{tabular}{@{}llccccc@{}}\n\\toprule\nModel & Stream & Acc. raw & Acc. one-hot & Persist. & F1 raw & F1 one-hot \\\\\n\\midrule\n" + blk(rows_a) + "\n\\bottomrule\n\\end{tabular}\n")
open(f"{OUT}/tab_catsens_trans.tex", "w").write("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\nModel & Stream & Top-1 raw & Top-1 one-hot & Markov & Top-3 raw & Top-3 one-hot & Markov \\\\\n\\midrule\n" + blk(rows_t) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(facts, open(f"{OUT}/facts_catsens.json", "w"), indent=1); print("ok", len(rows_a))
