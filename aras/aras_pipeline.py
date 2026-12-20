#!/usr/bin/env python3
"""
aras_pipeline.py -- ARAS experiments of the paper (audit, main, sensors, ablation, lagsens, cv).

Sub-commands (run in this order; each is resume-safe and writes JSON to --out_dir):
  audit      data-quality audit + preprocessing flow numbers
  selftest   sanity checks (features, autoregressive feature builder)  [fast]
  main       main results, 3 seeds for stochastic models,
             GLM with one-hot nominal inputs, transition benchmark, per-class F1,
             GLM coefficients, autoregressive roll-out (first seed only)
  sensors    fully sensor-based setting (time + sensors only, no label history)
  ablation   GLM feature-group ablation (stride-10 training)
  lagsens    GLM lag-window sensitivity (stride-10 training, occupancy encoding)
  cv         GLM walk-forward cross-validation (stride-10 training)

Protocol changes versus the submitted version
  * days are loaded in true chronological order (common.load_house fixed)
  * features are built ONCE on the continuous 30-day sequence, so lag / rolling-window /
    cross-resident features at the start of a day use the PREVIOUS DAY's real history
    (no backward fill); the first BURN=300 rows of the recording are dropped everywhere
  * test period = days 23-30, train = day 1 (row 300) .. day 22
  * GLM: nominal activity IDs (lags, most-frequent-activity) are one-hot encoded; the
    integer pair code 28*a1+a2 is dropped for the GLM (kept for tree models)
  * seeds: stochastic models (XGBoost, LightGBM, Random Forest) are run with --seeds;
    the GLM (lbfgs) is deterministic and is run once
"""
import argparse, json, os, re, time
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from common import load_house
import paper_features as pf
from paper_features import build_features_60, get_paper_models

DAY, BURN, TEST_DAYS, TOPK, PRE, WIN = 86400, 300, 8, 3, 3700, 3600
ALL_MODELS = ["GLM", "XGBoost", "LightGBM", "RandomForest"]
STOCHASTIC = {"XGBoost", "LightGBM", "RandomForest"}


# ------------------------------------------------------------------ data
_CACHE = {}


def get_house(path, cache_dir, tag):
    if tag in _CACHE:
        return _CACHE[tag]
    _CACHE.clear()
    data, nd = load_house(path)
    assert nd == 30 and len(data) == 30 * DAY, "expected 30 complete days"
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"{tag}_X60_chrono_v3.npy")
    _, _, _, names = build_features_60(data[:5000])
    if os.path.exists(f):
        X = np.load(f)
    else:
        print(f"  building features for house {tag} (one-off, a few minutes)...", flush=True)
        X, _, _, _ = build_features_60(data, leak_mode="causal", fill_mode="forward", day_offset=0, lag_k=5)
        np.save(f, X)
    assert names[36] == "R1_lag_1" and names[52] == "ActivityPairEncoding" and names[58] == "r1_most_freq_1h"
    H = dict(X=X, r1=data[:, 20].astype(np.int16), r2=data[:, 21].astype(np.int16),
             sensors=data[:, :20], names=names, N=len(data), raw=data)
    _CACHE[tag] = H
    return H


def split_ranges(N):
    te0 = N - TEST_DAYS * DAY
    return (BURN, te0), (te0, N)


GROUPS = dict(A=range(0, 14), B=range(14, 36), C=range(36, 46), D=range(46, 53), E=range(53, 56), F=range(56, 60))


def sel_cols(groups):
    return [i for g in groups for i in GROUPS[g]]


def is_nominal(n):
    return n.startswith("R1_lag_") or n.startswith("R2_lag_") or n in ("r1_most_freq_1h", "r2_most_freq_1h")


# ------------------------------------------------------------------ models
def make_glm(sel_names):
    num = [i for i, n in enumerate(sel_names) if not is_nominal(n) and n != "ActivityPairEncoding"]
    cat = [i for i, n in enumerate(sel_names) if is_nominal(n)]
    tr = [("num", StandardScaler(), num)]
    if cat:
        tr.append(("cat", OneHotEncoder(categories=[np.arange(1, 28, dtype=np.float32)] * len(cat),
                                        handle_unknown="ignore", sparse_output=True, dtype=np.float32), cat))
    ct = ColumnTransformer(tr, remainder="drop", sparse_threshold=1.0)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, class_weight="balanced", random_state=42)
    out_names = [sel_names[i] for i in num] + [f"{sel_names[i]}={c}" for i in cat for c in range(1, 28)]
    return Pipeline([("prep", ct), ("clf", clf)]), out_names


def make_model(name, seed, sel_names):
    if name == "GLM":
        return make_glm(sel_names)
    m = clone(get_paper_models()[name])
    m.set_params(random_state=seed)
    return m, None


# ------------------------------------------------------------------ evaluation
def build_markov(train_labels):
    from collections import Counter, defaultdict
    counts, glob = defaultdict(Counter), Counter()
    prev, cur = train_labels[:-1], train_labels[1:]
    ch = prev != cur
    for a, b in zip(prev[ch].tolist(), cur[ch].tolist()):
        counts[a][b] += 1
        glob[b] += 1
    return ({a: [c for c, _ in cn.most_common(TOPK)] for a, cn in counts.items()},
            [c for c, _ in glob.most_common(TOPK)])


def evaluate_resident(proba, enc, y_full, te0, te1, ytrain_full):
    cls = enc.classes_
    yte, yprev = y_full[te0:te1], y_full[te0 - 1:te1 - 1]
    n = len(yte)
    day = np.arange(n) // DAY
    pred = cls[np.argmax(proba, axis=1)]
    known = np.isin(yte, cls)
    correct = pred == yte
    o = {"per_day_n": np.bincount(day, minlength=TEST_DAYS).tolist(),
         "per_day_correct": np.bincount(day, weights=correct, minlength=TEST_DAYS).tolist(),
         "accuracy": float(correct.mean() * 100),
         "persistence_accuracy": float((yprev == yte).mean() * 100),
         "n_unknown_class_rows": int((~known).sum())}
    lab = np.unique(yte[known])
    p, r, f, _ = precision_recall_fscore_support(yte[known], pred[known], labels=lab, average="macro", zero_division=0)
    o.update(macro_precision=float(p), macro_recall=float(r), macro_f1=float(f),
             weighted_f1=float(f1_score(yte[known], pred[known], labels=lab, average="weighted", zero_division=0)))
    pcf = f1_score(yte[known], pred[known], labels=lab, average=None, zero_division=0)
    o["per_class_f1"] = {int(l): float(v) for l, v in zip(lab, pcf)}
    o["per_class_support"] = {int(l): int((yte == l).sum()) for l in lab}
    # ---- transition-level
    ev = (yte != yprev) & known
    idx = np.where(ev)[0]
    pr, y, d = yprev[idx], yte[idx], day[idx]
    pb = proba[idx]
    top = cls[np.argsort(-pb, axis=1)[:, :TOPK]]
    pm = pb.copy()
    pos = np.searchsorted(cls, pr)
    has = (pos < len(cls)) & (cls[np.minimum(pos, len(cls) - 1)] == pr)
    pm[np.where(has)[0], pos[has]] = -1.0
    topm = cls[np.argsort(-pm, axis=1)[:, :TOPK]]
    table, fb = build_markov(ytrain_full)
    mk = [table.get(int(a), fb) for a in pr]
    bc = lambda v: np.bincount(d, weights=v.astype(float), minlength=TEST_DAYS).tolist()
    o["transition"] = {
        "per_day_n": np.bincount(d, minlength=TEST_DAYS).tolist(),
        "n_unknown_excluded": int(((yte != yprev) & ~known).sum()),
        "model_top1": bc(top[:, 0] == y), "model_top3": bc((top == y[:, None]).any(1)),
        "changeaware_top1": bc(topm[:, 0] == y), "changeaware_top3": bc((topm == y[:, None]).any(1)),
        "markov_top1": bc(np.array([m[0] == t for m, t in zip(mk, y)])),
        "markov_top3": bc(np.array([t in m for m, t in zip(mk, y)])),
        "model_predicts_previous": bc(top[:, 0] == pr),
    }
    return o


def top_coefficients(model, enc, out_names, acts=(11, 12, 14, 2), k=8):
    coef = model.named_steps["clf"].coef_
    res = {}
    for a in acts:
        w = np.where(enc.classes_ == a)[0]
        if len(w):
            c = coef[w[0]]
            o = np.argsort(-np.abs(c))[:k]
            res[str(a)] = [(out_names[i], float(c[i])) for i in o]
    return res


# ------------------------------------------------------------------ autoregressive roll-out
def _lut(d, default):
    a = np.full(28, default, dtype=np.float32)
    for k, v in d.items():
        a[k] = v
    return a


PRIO, NOISE = _lut(pf.ACTIVITY_PRIORITY, 3), _lut(pf.ACTIVITY_NOISE_TOL, 3)
CATID = np.array([pf.CATEGORY_LIST.index(pf.ACTIVITY_CATEGORY.get(a, "Other")) for a in range(28)])
SEV = np.zeros((28, 28), np.float32)
for (_a, _b), _s in pf.CONFLICT_SEVERITY.items():
    SEV[_a, _b] = _s
QUIET = np.zeros(28, bool); QUIET[list(pf.QUIET_ACTIVITIES)] = True
BATH = np.zeros(28, bool); BATH[list(pf.BATHROOM_ACTIVITIES)] = True


def rollout(H, fitted, starts, horizon, teacher=False):
    """Vectorised over S segments. Label-derived features are rebuilt step by step from a label history that
    holds TRUE labels before the segment start and the model's OWN predictions afterwards (teacher=True
    feeds the truth instead -- used to validate the incremental feature builder against the batch features)."""
    X, r = H["X"], (H["r1"], H["r2"])
    S, T = len(starts), PRE + horizon
    st = np.asarray(starts)
    lab = np.zeros((2, S, T), np.int64)
    for k in range(2):
        for s in range(S):
            lab[k, s, :PRE] = r[k][st[s] - PRE:st[s]]
    cnt = np.zeros((2, S, 28))
    for k in range(2):
        for s in range(S):
            cnt[k, s] = np.bincount(lab[k, s, PRE - WIN:PRE], minlength=28)
    isync, iconf = np.ones((S, T)), np.zeros((S, T))
    isync[:, 1:PRE + 1] = lab[0, :, :PRE] == lab[1, :, :PRE]
    iconf[:, 1:PRE + 1] = SEV[lab[0, :, :PRE], lab[1, :, :PRE]] > 0
    preds = np.zeros((2, S, horizon), np.int64)
    maxdiff = 0.0
    for h in range(horizon):
        t = PRE + h
        rows = st + h
        a1, a2 = lab[0, :, t - 1], lab[1, :, t - 1]
        isync[:, t - 1] = lab[0, :, t - 2] == lab[1, :, t - 2]
        iconf[:, t - 1] = SEV[lab[0, :, t - 2], lab[1, :, t - 2]] > 0
        row = np.empty((S, 60), np.float32)
        row[:, :36] = X[rows, :36]
        for lag in range(1, 6):
            row[:, 35 + lag] = lab[0, :, t - lag]
            row[:, 40 + lag] = lab[1, :, t - lag]
        row[:, 46] = a1 == a2
        row[:, 47] = CATID[a1] == CATID[a2]
        row[:, 48] = (a1 != 2) & (a2 != 2)
        row[:, 49] = (a1 == 2) ^ (a2 == 2)
        row[:, 50] = np.abs(PRIO[a1] - PRIO[a2])
        row[:, 51] = np.abs(NOISE[a1] - NOISE[a2])
        row[:, 52] = 28 * a1 + a2
        row[:, 53] = ((a1 == 12) & QUIET[a2]) | ((a2 == 12) & QUIET[a1])
        row[:, 54] = SEV[a1, a2]
        row[:, 55] = BATH[a1] & BATH[a2] & (a1 != a2)
        row[:, 56] = isync[:, t - WIN:t].mean(1)
        row[:, 57] = iconf[:, t - WIN:t].mean(1)
        row[:, 58] = np.argmax(cnt[0][:, 1:], axis=1) + 1
        row[:, 59] = np.argmax(cnt[1][:, 1:], axis=1) + 1
        if teacher:
            maxdiff = max(maxdiff, float(np.abs(row - X[rows]).max()))
            new = [r[0][rows], r[1][rows]]
        else:
            new = []
            for k in (1, 2):
                model, enc = fitted[k]
                new.append(enc.classes_[np.argmax(model.predict_proba(row), axis=1)])
        for k in range(2):
            lab[k, :, t] = new[k]
            preds[k, :, h] = new[k]
            np.add.at(cnt[k], (np.arange(S), new[k]), 1)
            np.add.at(cnt[k], (np.arange(S), lab[k, :, t - WIN]), -1)
    return preds, maxdiff


def rollout_starts(N, per_day=6):
    te0 = N - TEST_DAYS * DAY
    return [te0 + d * DAY + int(hr * 3600) for d in range(TEST_DAYS) for hr in (1, 5, 9, 13, 17, 21)][:TEST_DAYS * per_day]


def autoregressive_eval(H, fitted, sel, horizon=900):
    starts = rollout_starts(H["N"])
    S = len(starts)
    preds, _ = rollout(H, {k: (_Sel(v[0], sel), v[1]) for k, v in fitted.items()}, starts, horizon)
    out = {"horizon_s": horizon, "n_segments": S}
    rows = (np.asarray(starts)[:, None] + np.arange(horizon)[None, :])
    for k, key in ((0, "R1"), (1, "R2")):
        truth = (H["r1"], H["r2"])[k][rows]
        model, enc = fitted[k + 1]
        tf = enc.classes_[np.argmax(model.predict_proba(H["X"][rows.ravel()][:, sel]), axis=1)].reshape(S, horizon)
        last = (H["r1"], H["r2"])[k][np.asarray(starts) - 1][:, None]
        buckets = {"1-60s": (0, 60), "61-300s": (60, 300), "301-900s": (300, horizon)}
        res = {}
        for name, arr in (("autoregressive", preds[k]), ("teacher_forced_true_history", tf),
                          ("persist_last_true_label", np.repeat(last, horizon, 1))):
            ok = arr == truth
            res[name] = {"overall": float(ok.mean() * 100), **{b: float(ok[:, a:z].mean() * 100) for b, (a, z) in buckets.items()}}
        out[key] = res
    return out


class _Sel:
    """wrap a fitted model so predict_proba gets only the selected columns"""
    def __init__(self, m, sel): self.m, self.sel = m, sel
    def predict_proba(self, X): return self.m.predict_proba(X[:, self.sel])


# ------------------------------------------------------------------ helpers
def jload(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def jsave(p, d):
    json.dump(d, open(p, "w"), indent=1)


def houses(args):
    return [("A", args.house_a), ("B", args.house_b)]


def common_args(ap):
    ap.add_argument("--house_a", required=True); ap.add_argument("--house_b", required=True)
    ap.add_argument("--out_dir", default="results_rev"); ap.add_argument("--cache_dir", default="cache_rev")
    ap.add_argument("--stride", type=int, default=0, help="training stride (0 = command default)")


# ------------------------------------------------------------------ commands
def cmd_audit(a):
    out = {}
    for hn, path in houses(a):
        files = sorted([f for f in os.listdir(path) if re.match(r"DAY_\d+\.txt$", f)], key=lambda f: int(re.findall(r"\d+", f)[0]))
        rec = {"files": len(files), "days": []}
        for f in files:
            d = np.loadtxt(os.path.join(path, f), dtype=int)
            s, l1, l2 = d[:, :20], d[:, 20], d[:, 21]
            rec["days"].append({"file": f, "rows": int(len(d)), "cols": int(d.shape[1]),
                                "sensor_values": sorted(set(np.unique(s).tolist())),
                                "label_min": int(min(l1.min(), l2.min())), "label_max": int(max(l1.max(), l2.max())),
                                "zero_labels": int(((l1 == 0) | (l2 == 0)).sum()),
                                "all_zero_sensor_rows_pct": float((s.sum(1) == 0).mean() * 100),
                                "R1_transitions": int((l1[1:] != l1[:-1]).sum()), "R2_transitions": int((l2[1:] != l2[:-1]).sum()),
                                "R1_constant_day": bool(len(np.unique(l1)) == 1), "R2_constant_day": bool(len(np.unique(l2)) == 1),
                                "R1_distinct": int(len(np.unique(l1))), "R2_distinct": int(len(np.unique(l2)))})
        H = get_house(path, a.cache_dir, hn)
        (tr0, tr1), (te0, te1) = split_ranges(H["N"])
        flow = {"raw_rows": H["N"], "burn_in_dropped": BURN, "train_rows": tr1 - tr0, "test_rows": te1 - te0,
                "train_days": f"1..{tr1 // DAY}", "test_days": f"{tr1 // DAY + 1}..30"}
        for k, y in (("R1", H["r1"]), ("R2", H["r2"])):
            tr, te = y[tr0:tr1], y[te0:te1]
            tt = set(np.unique(te)) - set(np.unique(tr))
            flow[k] = {"classes_train": int(len(np.unique(tr))), "classes_test": int(len(np.unique(te))),
                       "test_classes_unseen_in_train": sorted(int(x) for x in tt),
                       "test_rows_in_unseen_classes": int(np.isin(te, list(tt)).sum()),
                       "test_transitions": int((te != y[te0 - 1:te1 - 1]).sum())}
        rec["flow"] = flow
        out[hn] = rec
        const = [(d["file"], r) for d in rec["days"] for r in ("R1", "R2") if d[f"{r}_constant_day"]]
        bad = [d["file"] for d in rec["days"] if d["rows"] != DAY or d["zero_labels"] or d["sensor_values"] != [0, 1]]
        print(f"House {hn}: {len(files)} files; files violating (86400 rows / labels>0 / binary sensors): {bad or 'none'}")
        print(f"  constant-label days: {const or 'none'}")
        print(f"  flow: {flow}")
    jsave(os.path.join(a.out_dir, "audit.json"), out)


def cmd_selftest(a):
    for hn, path in houses(a):
        H = get_house(path, a.cache_dir, hn)
        st = rollout_starts(H["N"])[::5][:8]
        _, md = rollout(H, None, st, 200, teacher=True)
        print(f"House {hn}: incremental feature builder vs batch features, max |diff| = {md:.2e}")
        assert md < 1e-4, "feature builder mismatch"
        N = H["N"]; (tr0, tr1), _ = split_ranges(N)
        # causality probe: perturbing a FUTURE label must not change feature rows before it
        r1b = H["r1"].copy(); r1b[tr1 + 1000] = (r1b[tr1 + 1000] % 27) + 1
        d2 = H["raw"].copy(); d2[:, 20] = r1b
        Xb, _, _, _ = build_features_60(d2[tr1 - 5000:tr1 + 2000], day_offset=0)
        Xa, _, _, _ = build_features_60(H["raw"][tr1 - 5000:tr1 + 2000], day_offset=0)
        diff_rows = np.where(np.abs(Xa - Xb).max(1) > 0)[0]
        print(f"  first row affected by perturbing label at +1000: +{diff_rows.min() if len(diff_rows) else None} (expect >= 1001)")
        assert len(diff_rows) == 0 or diff_rows.min() >= 1001
    print("selftest OK")


def cmd_main(a, setting="privileged"):
    out = os.path.join(a.out_dir, f"main_{setting}.json")
    R = jload(out)
    groups = "ABCDEF" if setting == "privileged" else "AB"
    sel = sel_cols(groups)
    seeds = a.seeds if setting == "privileged" else a.seeds[:1]
    stride = a.stride or 1
    for hn, path in houses(a):
        H = get_house(path, a.cache_dir, hn)
        names = [H["names"][i] for i in sel]
        (tr0, tr1), (te0, te1) = split_ranges(H["N"])
        Xtr, Xte = H["X"][tr0:tr1:stride][:, sel], H["X"][te0:te1][:, sel]
        for mname in a.models:
            for seed in (seeds[:1] if mname == "GLM" else seeds):
                key = f"{hn}_{mname}_s{seed}"
                do_ar = setting == "privileged" and not a.no_ar and seed == seeds[0]
                if key in R and (not do_ar or "autoregressive" in R[key]):
                    continue
                t0 = time.time(); rec = {"seed": seed, "setting": setting, "n_features_input": len(sel)}
                fitted = {}
                for res, y in ((1, H["r1"]), (2, H["r2"])):
                    enc = LabelEncoder().fit(np.unique(y[tr0:tr1:stride]))
                    model, outn = make_model(mname, seed, names)
                    model.fit(Xtr, enc.transform(y[tr0:tr1:stride]).astype(np.int32))
                    proba = model.predict_proba(Xte)
                    rec[f"R{res}"] = evaluate_resident(proba, enc, y, te0, te1, y[tr0:tr1])
                    if mname == "GLM":
                        rec[f"R{res}"]["glm_top_coefficients"] = top_coefficients(model, enc, outn)
                        rec[f"R{res}"]["glm_design_columns"] = len(outn)
                    if do_ar:
                        fitted[res] = (model, enc)
                    del proba
                    if not do_ar:
                        del model
                if do_ar:
                    rec["autoregressive"] = autoregressive_eval(H, fitted, sel)
                    del fitted
                rec["seconds"] = round(time.time() - t0, 1)
                R[key] = rec; jsave(out, R)
                print(f"  {key:<22} acc R1={rec['R1']['accuracy']:.2f} R2={rec['R2']['accuracy']:.2f}  "
                      f"macroF1 {rec['R1']['macro_f1']:.3f}/{rec['R2']['macro_f1']:.3f}  [{rec['seconds']}s]"
                      + (f"  AR@900s R1 {rec['autoregressive']['R1']['autoregressive']['overall']:.1f}%" if "autoregressive" in rec else ""), flush=True)


def _glm_acc(Xtr, ytr, Xte, yte, names):
    enc = LabelEncoder().fit(np.unique(ytr))
    model, _ = make_glm(names)
    model.fit(Xtr, enc.transform(ytr).astype(np.int32))
    pred = enc.classes_[np.argmax(model.predict_proba(Xte), axis=1)]
    day = np.arange(len(yte)) // DAY
    ok = pred == yte
    return {"accuracy": float(ok.mean() * 100), "per_day_n": np.bincount(day, minlength=TEST_DAYS).tolist(),
            "per_day_correct": np.bincount(day, weights=ok, minlength=TEST_DAYS).tolist()}


def cmd_ablation(a):
    out = os.path.join(a.out_dir, "ablation.json"); R = jload(out); stride = a.stride or 10
    cfgs = {"full": "ABCDEF", "no_lag": "ABDEF", "no_cross_resident": "ABCEF", "no_conflict_risk": "ABCDF",
            "no_fpgrowth": "ABCDE"}
    for hn, path in houses(a):
        H = get_house(path, a.cache_dir, hn)
        (tr0, tr1), (te0, te1) = split_ranges(H["N"])
        for cname in list(cfgs) + ["sensors_only"]:
            sel = list(range(14, 34)) if cname == "sensors_only" else sel_cols(cfgs[cname])
            names = [H["names"][i] for i in sel]
            for res, y in (("R1", H["r1"]), ("R2", H["r2"])):
                key = f"{hn}_{res}_{cname}"
                if key in R: continue
                t0 = time.time()
                r = _glm_acc(H["X"][tr0:tr1:stride][:, sel], y[tr0:tr1:stride], H["X"][te0:te1][:, sel], y[te0:te1], names)
                r["seconds"] = round(time.time() - t0, 1); R[key] = r; jsave(out, R)
                print(f"  {key:<32} acc={r['accuracy']:.2f} [{r['seconds']}s]", flush=True)


def occupancy(r, k):
    N = len(r); o = np.zeros((N, 27), np.float32); t = np.arange(N)
    for c in range(1, 28):
        cs = np.concatenate([[0], np.cumsum(r == c, dtype=np.int32)])
        lo = np.maximum(t - k, 0)
        o[:, c - 1] = (cs[t] - cs[lo]) / np.maximum(t - lo, 1)
    return o


def cmd_lagsens(a):
    out = os.path.join(a.out_dir, "lagsens.json"); R = jload(out); stride = a.stride or 10
    for hn, path in houses(a):
        H = get_house(path, a.cache_dir, hn)
        (tr0, tr1), (te0, te1) = split_ranges(H["N"])
        base = sel_cols("ABDEF"); bnames = [H["names"][i] for i in base]
        for k in (1, 5, 30, 60, 300):
            if all(f"{hn}_{r}_k{k}" in R for r in ("R1", "R2")): continue
            O = np.hstack([occupancy(H["r1"], k), occupancy(H["r2"], k)])
            X = np.hstack([H["X"][:, base], O]); names = bnames + [f"occ_R1_{c}" for c in range(1, 28)] + [f"occ_R2_{c}" for c in range(1, 28)]
            for res, y in (("R1", H["r1"]), ("R2", H["r2"])):
                key = f"{hn}_{res}_k{k}"
                if key in R: continue
                t0 = time.time()
                r = _glm_acc(X[tr0:tr1:stride], y[tr0:tr1:stride], X[te0:te1], y[te0:te1], names)
                r["n_features"] = X.shape[1]; r["seconds"] = round(time.time() - t0, 1); R[key] = r; jsave(out, R)
                print(f"  {key:<16} acc={r['accuracy']:.2f} [{r['seconds']}s]", flush=True)
            del X, O


def cmd_cv(a):
    out = os.path.join(a.out_dir, "cv.json"); R = jload(out); stride = a.stride or 10
    sel = sel_cols("ABCDEF")
    for hn, path in houses(a):
        H = get_house(path, a.cache_dir, hn); names = [H["names"][i] for i in sel]
        for res, y in (("R1", H["r1"]), ("R2", H["r2"])):
            for ntr in (5, 10, 15, 20, 25):
                key = f"{hn}_{res}_train{ntr}"
                if key in R: continue
                t0 = time.time(); tr1, te1 = ntr * DAY, (ntr + 5) * DAY
                r = _glm_acc(H["X"][BURN:tr1:stride][:, sel], y[BURN:tr1:stride], H["X"][tr1:te1][:, sel], y[tr1:te1], names)
                r["seconds"] = round(time.time() - t0, 1); R[key] = r; jsave(out, R)
                print(f"  {key:<20} acc={r['accuracy']:.2f} [{r['seconds']}s]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "selftest", "main", "sensors", "ablation", "lagsens", "cv"])
    common_args(ap)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--no_ar", action="store_true", help="skip the autoregressive roll-out (saves memory)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    {"audit": cmd_audit, "selftest": cmd_selftest, "main": cmd_main, "sensors": lambda x: cmd_main(x, "sensors"),
     "ablation": cmd_ablation, "lagsens": cmd_lagsens, "cv": cmd_cv}[a.cmd](a)


if __name__ == "__main__":
    main()
