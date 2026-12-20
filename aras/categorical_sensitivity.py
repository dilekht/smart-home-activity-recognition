"""Categorical-representation sensitivity for the tree models (privileged history, groups A-F).

Main experiments feed the tree models the 60 raw columns, in which activity identifiers are integer codes.
Here each tree model is fitted twice on the same rows: (i) raw integer codes, (ii) the representation used by
the GLM (the 12 nominal activity columns one-hot encoded, the pair code dropped, the rest unchanged).
Training uses every STRIDE-th training row for both variants, so the two are directly comparable.

    python categorical_sensitivity.py --house_a "House A" --house_b "House B" --out_dir results --cache_dir cache \
        --models XGBoost LightGBM RandomForest --seeds 42 --stride 10
"""
import argparse, json, os, time
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import aras_pipeline as rp


def onehot_wrap(model, names):
    num = [i for i, n in enumerate(names) if not rp.is_nominal(n) and n != "ActivityPairEncoding"]
    cat = [i for i, n in enumerate(names) if rp.is_nominal(n)]
    ct = ColumnTransformer([("num", "passthrough", num),
                            ("cat", OneHotEncoder(categories=[np.arange(1, 28, dtype=np.float32)] * len(cat),
                                                  handle_unknown="ignore", sparse_output=False, dtype=np.float32), cat)],
                           remainder="drop")
    return Pipeline([("prep", ct), ("clf", model)])


def main():
    ap = argparse.ArgumentParser(); rp.common_args(ap)
    ap.add_argument("--models", nargs="+", default=["XGBoost", "LightGBM", "RandomForest"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42]); ap.add_argument("--n_jobs", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "categorical_sensitivity.json")
    R = json.load(open(out)) if os.path.exists(out) else {}
    sel = rp.sel_cols("ABCDEF"); stride = a.stride or 10
    for hn, path in rp.houses(a):
        H = rp.get_house(path, a.cache_dir, hn); names = [H["names"][i] for i in sel]
        (tr0, tr1), (te0, te1) = rp.split_ranges(H["N"])
        Xtr, Xte = H["X"][tr0:tr1:stride][:, sel], H["X"][te0:te1][:, sel]
        for mname in a.models:
            for seed in a.seeds:
                for variant in ("raw_integer", "onehot"):
                    key = f"{hn}_{mname}_{variant}_s{seed}"
                    if key in R: continue
                    t0 = time.time(); rec = {"seed": seed, "variant": variant, "stride": stride}
                    for res, y in ((1, H["r1"]), (2, H["r2"])):
                        enc = LabelEncoder().fit(np.unique(y[tr0:tr1:stride]))
                        m = clone(rp.get_paper_models()[mname]); m.set_params(random_state=seed)
                        if a.n_jobs:
                            try: m.set_params(n_jobs=a.n_jobs)
                            except ValueError: pass
                        model = onehot_wrap(m, names) if variant == "onehot" else m
                        model.fit(Xtr, enc.transform(y[tr0:tr1:stride]).astype(np.int32))
                        rec[f"R{res}"] = rp.evaluate_resident(model.predict_proba(Xte), enc, y, te0, te1, y[tr0:tr1])
                        del model
                    rec["seconds"] = round(time.time() - t0, 1); R[key] = rec; json.dump(R, open(out, "w"), indent=1)
                    print(f"  {key:<40} acc R1={rec['R1']['accuracy']:.2f} R2={rec['R2']['accuracy']:.2f} "
                          f"macroF1 {rec['R1']['macro_f1']:.3f}/{rec['R2']['macro_f1']:.3f} [{rec['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
