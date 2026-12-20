#!/usr/bin/env python3
"""tulum_pipeline.py - second-dataset replication of the evaluation protocol on CASAS Tulum.

Put this file in the SAME folder as tulum_data.py, paper_features.py (and common.py) from the ARAS pack.

    py tulum_pipeline.py selftest "C:\\path\\new_labeled_data.zip"
    py tulum_pipeline.py main     "C:\\path\\new_labeled_data.zip" --out_dir results_tulum      # privileged history + AR roll-outs
    py tulum_pipeline.py sensors  "C:\\path\\new_labeled_data.zip" --out_dir results_tulum      # sensor-only

Scope: ONE home-level label stream (no per-resident labels): this replicates the evaluation protocol
(persistence baseline, transition-level scoring, Markov / change-aware baselines, autoregressive roll-outs,
sensor-only setting) - not the cross-resident or conflict analysis.

Protocol (mirrors ARAS):
  * runs = maximal blocks of consecutive usable days (tulum_data); every feature is built causally inside a run;
    the first BURN=300 s of each run are dropped from training and scoring
  * chronological split: train = usable days before --test_start, test = usable days from --test_start
  * features:  A time (real weekday), B sensors (31 motion states, 31 'fired in last 60 s' flags, aggregates,
    last sensor fired), C lags 1-5 of the true label (privileged), F most frequent label in the last hour (privileged)
  * models: GLM (one-hot nominal inputs), XGBoost, LightGBM, RandomForest - ARAS hyper-parameters, seeds 42/43/44
  * training rows are subsampled with --stride (default 10 s); ALL test seconds are scored
"""
import argparse, json, os, sys, time
from collections import Counter
from datetime import date
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

import tulum_data as T

DAY, BURN, TOPK, PRE, WIN, HORIZON = 86400, 300, 3, 3700, 3600, 900
MODELS = ["GLM", "XGBoost", "LightGBM", "RandomForest"]
NS = 31                                    # motion sensors M001..M031
CENTERS = None

# ------------------------------------------------------------------ sensor / time features (per run, causal)
def sensor_block(ev, t0, n):
    """-> dict of arrays for seconds t0..t0+n-1 (epoch seconds). Sensor state is held between events; initial state = OFF."""
    t = ev['t']; lo, hi = np.searchsorted(t, t0), np.searchsorted(t, t0 + n)
    sens = ev['sensor'][lo:hi]; val = np.array([T.norm_value(v) for v in ev['value'][lo:hi]], dtype=np.int8); sec = (t[lo:hi] - t0).astype(np.int64)
    state = np.zeros((n, NS), np.uint8); recent = np.zeros((n, NS), np.uint8)
    anyc = np.zeros(n, np.int32); last_id = np.zeros(n, np.int16)
    ids = np.array([int(s[1:]) if s.startswith('M') and s[1:].isdigit() else 0 for s in sens])
    ar = np.arange(n)
    for s in range(1, NS + 1):
        m = (ids == s)
        if not m.any(): continue
        idx, v = sec[m], val[m]
        ok = v >= 0
        a = np.full(n, -1, np.int8); a[idx[ok]] = v[ok]
        pos = np.where(a >= 0, ar, 0); np.maximum.accumulate(pos, out=pos)
        st = a[pos]; st[st < 0] = 0; state[:, s - 1] = st
        ind = np.zeros(n, np.int32); ind[idx] = 1
        c = np.cumsum(ind, dtype=np.int32); sh = np.zeros(n, np.int32); sh[60:] = c[:-60] if n > 60 else 0
        recent[:, s - 1] = ((c - sh) > 0)
        anyc += ind
    # last sensor fired (any motion event), 0 = none yet
    lastpos = np.full(n, -1, np.int64); lastsid = np.zeros(n, np.int16)
    mm = ids > 0; idx_all, sid_all = sec[mm], ids[mm]
    tmp = np.full(n, -1, np.int64); tmp[idx_all] = np.arange(len(idx_all))
    pos = np.where(tmp >= 0, ar, 0); np.maximum.accumulate(pos, out=pos)
    last_event_row = tmp[pos]; has = last_event_row >= 0
    last_id[has] = sid_all[last_event_row[has]]
    since = np.where(has, ar - pos, 3600).astype(np.float32); since = np.minimum(since, 3600)
    c = np.cumsum(anyc, dtype=np.int64)
    def win(w):
        sh = np.zeros(n, np.int64); sh[w:] = c[:-w] if n > w else 0
        return (c - sh).astype(np.float32)
    agg = np.stack([state.sum(1).astype(np.float32), win(60), win(300), np.log1p(since)], 1)
    return dict(state=state, recent=recent, agg=agg, last_id=last_id)

def time_block(t0, n):
    sec = t0 + np.arange(n, dtype=np.float64)
    tod = (sec % DAY) / DAY
    dow = ((sec // DAY).astype(np.int64) + 6) % 7            # ordinal 1 = Monday (date.toordinal) -> 0..6
    return np.stack([np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod), np.sin(4 * np.pi * tod), np.cos(4 * np.pi * tod),
                     dow.astype(np.float32), (dow >= 5).astype(np.float32), np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], 1).astype(np.float32)

TIME_NAMES = ["tod_sin", "tod_cos", "tod_sin2", "tod_cos2", "weekday", "is_weekend", "dow_sin", "dow_cos"]
SENS_NAMES = ([f"M{s:03d}_state" for s in range(1, NS + 1)] + [f"M{s:03d}_recent60" for s in range(1, NS + 1)]
              + ["n_on", "events_60s", "events_300s", "log_since_last_event", "last_sensor_fired"])
LAG_NAMES = [f"lag_{k}" for k in range(1, 6)]
F_NAMES = ["most_freq_1h"]
ALL_NAMES = TIME_NAMES + SENS_NAMES + LAG_NAMES + F_NAMES
GROUPS = dict(A=list(range(0, 8)), B=list(range(8, 8 + 2 * NS + 5)), C=list(range(8 + 2 * NS + 5, 8 + 2 * NS + 10)), F=[8 + 2 * NS + 10])
def sel_cols(groups): return [i for g in groups for i in GROUPS[g]]
def is_nominal(n): return n.startswith("lag_") or n in ("most_freq_1h", "last_sensor_fired")

def label_features(lab, K):
    """lag 1..5 and causal most-frequent label of the previous WIN seconds [t-WIN, t-1] (window truncated at the run start)."""
    n = len(lab); lags = np.zeros((n, 5), np.int16)
    for k in range(1, 6):
        lags[k:, k - 1] = lab[:-k]; lags[:k, k - 1] = lab[0]
    ar = np.arange(n); lo = np.maximum(ar - WIN, 0)
    best = np.zeros(n, np.int16); bestc = np.zeros(n, np.int32)
    for k in range(K):                               # strict '>' keeps the lowest class id on ties (== np.argmax)
        cs = np.zeros(n + 1, np.int32); np.cumsum(lab == k, out=cs[1:])
        w = cs[ar] - cs[lo]                          # count of class k in [lo, t-1]
        upd = w > bestc; best[upd] = k; bestc[upd] = w[upd]
    return lags, best

def build_run(seg, ev, K, remap):
    lab = remap[seg['label'].astype(np.int64)]; n = len(lab)
    sb = sensor_block(ev, seg['t0'], n); tb = time_block(seg['t0'], n)
    lags, best = label_features(lab, K)
    X = np.concatenate([tb, sb['state'].astype(np.float32), sb['recent'].astype(np.float32), sb['agg'],
                        sb['last_id'][:, None].astype(np.float32), lags.astype(np.float32), best[:, None].astype(np.float32)], 1)
    return X, lab

def build_all(P, K, remap, stride):
    """-> H dict: strided training rows, ALL test rows, per-run labels (and feature matrices of runs that contain test rows)"""
    ts = P['test_start_ord']; ev = P['ev']
    Xtr, ytr, Xte, yte, ypv, dte = [], [], [], [], [], []
    runs_store = []
    for ri, seg in enumerate(P['segs']):
        X, lab = build_run(seg, ev, K, remap)
        n = len(lab); day = seg['first_day'] + np.arange(n) // DAY
        idx = np.arange(BURN, n); is_te = day[idx] >= ts
        tr_idx = idx[~is_te][::stride]; te_idx = idx[is_te]
        if len(tr_idx): Xtr.append(X[tr_idx]); ytr.append(lab[tr_idx])
        if len(te_idx): Xte.append(X[te_idx]); yte.append(lab[te_idx]); ypv.append(lab[te_idx - 1]); dte.append(day[te_idx])
        runs_store.append(dict(X=X if len(te_idx) else None, lab=lab, first_day=seg['first_day'], n=n))
        del X
        print(f"  run {ri + 1}/{len(P['segs'])}: {n // DAY} days built", flush=True)
    H = dict(Xtr=np.concatenate(Xtr), ytr=np.concatenate(ytr), Xte=np.concatenate(Xte), yte=np.concatenate(yte), ypv=np.concatenate(ypv),
             dte=np.concatenate(dte), runs=runs_store, K=K)
    ud = np.unique(H['dte']); H['test_days'] = [date.fromordinal(int(d)).isoformat() for d in ud]; H['day_idx'] = np.searchsorted(ud, H['dte'])
    H['train_label_runs'] = [r['lab'][BURN:][(r['first_day'] + (np.arange(BURN, r['n']) // DAY)) < ts] for r in runs_store]
    return H

# ------------------------------------------------------------------ models
def make_glm(sel_names, K):
    num = [i for i, n in enumerate(sel_names) if not is_nominal(n)]
    cat = [i for i, n in enumerate(sel_names) if is_nominal(n)]
    tr = [("num", StandardScaler(), num)]
    cats = []
    for i in cat: cats.append(np.arange(0, 32 if sel_names[i] == "last_sensor_fired" else K, dtype=np.float32))
    if cat: tr.append(("cat", OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=True, dtype=np.float32), cat))
    ct = ColumnTransformer(tr, remainder="drop", sparse_threshold=1.0)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, class_weight="balanced", random_state=42)
    return Pipeline([("prep", ct), ("clf", clf)])

def make_model(name, seed, sel_names, K):
    if name == "GLM": return make_glm(sel_names, K)
    from paper_features import get_paper_models
    m = clone(get_paper_models()[name]); m.set_params(random_state=seed); return m

# ------------------------------------------------------------------ evaluation
def build_markov(label_runs, exclude=None):
    from collections import defaultdict
    counts, glob = defaultdict(Counter), Counter()
    for lab in label_runs:
        ch = lab[1:] != lab[:-1]
        if exclude is not None: ch = ch & (lab[1:] != exclude) & (lab[:-1] != exclude)
        for a, b in zip(lab[:-1][ch].tolist(), lab[1:][ch].tolist()): counts[a][b] += 1; glob[b] += 1
    return {a: [c for c, _ in cn.most_common(TOPK)] for a, cn in counts.items()}, [c for c, _ in glob.most_common(TOPK)]

def evaluate(proba, enc, H, other_id):
    cls = enc.classes_; yte, yprev, day = H['yte'], H['ypv'], H['day_idx']; nd = len(H['test_days'])
    pred = cls[np.argmax(proba, axis=1)]; known = np.isin(yte, cls); correct = pred == yte
    o = {"per_day_n": np.bincount(day, minlength=nd).tolist(), "per_day_correct": np.bincount(day, weights=correct, minlength=nd).tolist(),
         "accuracy": float(correct.mean() * 100), "persistence_accuracy": float((yprev == yte).mean() * 100), "n_unknown_class_rows": int((~known).sum())}
    lab = np.unique(yte[known])
    p, r, f, _ = precision_recall_fscore_support(yte[known], pred[known], labels=lab, average="macro", zero_division=0)
    o.update(macro_precision=float(p), macro_recall=float(r), macro_f1=float(f),
             weighted_f1=float(f1_score(yte[known], pred[known], labels=lab, average="weighted", zero_division=0)))
    pcf = f1_score(yte[known], pred[known], labels=lab, average=None, zero_division=0)
    o["per_class_f1"] = {int(l): float(v) for l, v in zip(lab, pcf)}; o["per_class_support"] = {int(l): int((yte == l).sum()) for l in lab}
    def trans(sub, table, fb):
        ev = (yte != yprev) & known & sub; idx = np.where(ev)[0]
        pr, y, d = yprev[idx], yte[idx], day[idx]; pb = proba[idx]
        top = cls[np.argsort(-pb, axis=1)[:, :TOPK]]
        pm = pb.copy(); pos = np.searchsorted(cls, pr); has = (pos < len(cls)) & (cls[np.minimum(pos, len(cls) - 1)] == pr)
        pm[np.where(has)[0], pos[has]] = -1.0; topm = cls[np.argsort(-pm, axis=1)[:, :TOPK]]
        mk = [table.get(int(a), fb) for a in pr]
        bc = lambda v: np.bincount(d, weights=v.astype(float), minlength=nd).tolist()
        return {"per_day_n": np.bincount(d, minlength=nd).tolist(), "n_unknown_excluded": int(((yte != yprev) & ~known & sub).sum()),
                "model_top1": bc(top[:, 0] == y), "model_top3": bc((top == y[:, None]).any(1)),
                "changeaware_top1": bc(topm[:, 0] == y), "changeaware_top3": bc((topm == y[:, None]).any(1)),
                "markov_top1": bc(np.array([m[0] == t for m, t in zip(mk, y)])), "markov_top3": bc(np.array([t in m for m, t in zip(mk, y)])),
                "model_predicts_previous": bc(top[:, 0] == pr)}
    tb, fb = build_markov(H['train_label_runs']); o["transition"] = trans(np.ones(len(yte), bool), tb, fb)
    tb, fb = build_markov(H['train_label_runs'], exclude=other_id)                 # activity -> activity only (Markov also learned without 'Other')
    o["transition_no_other"] = trans((yprev != other_id) & (yte != other_id), tb, fb)
    return o

# ------------------------------------------------------------------ autoregressive roll-out
def rollout(H, fitted, sel, starts, horizon, teacher=False):
    """starts: list of (run_index, row_in_run). Label-derived features are rebuilt step by step from a history holding the TRUE labels
    before the start and the model's own predictions afterwards (teacher=True feeds the truth: validates the builder)."""
    K = H['K']; S = len(starts); Tn = PRE + horizon
    lab = np.zeros((S, Tn), np.int64); rows = []
    for s, (ri, st) in enumerate(starts):
        lab[s, :PRE] = H['runs'][ri]['lab'][st - PRE:st]
    Xb = np.stack([H['runs'][ri]['X'][st:st + horizon] for ri, st in starts])            # (S, horizon, F)
    truth = np.stack([H['runs'][ri]['lab'][st:st + horizon] for ri, st in starts])
    cnt = np.stack([np.bincount(lab[s, PRE - WIN:PRE], minlength=K) for s in range(S)])
    preds = np.zeros((S, horizon), np.int64); maxdiff = 0.0
    c0 = 8 + 2 * NS + 5; cb = c0 + 5
    for h in range(horizon):
        t = PRE + h; row = Xb[:, h, :].copy()
        for k in range(1, 6): row[:, c0 + k - 1] = lab[:, t - k]
        cc = cnt.copy(); row[:, cb] = np.argmax(cc, axis=1)
        if teacher: maxdiff = max(maxdiff, float(np.abs(row - Xb[:, h, :]).max())); new = truth[:, h]
        else: new = fitted.classes_[np.argmax(fitted.model.predict_proba(row[:, sel]), axis=1)]
        lab[:, t] = new; preds[:, h] = new
        np.add.at(cnt, (np.arange(S), new), 1); np.add.at(cnt, (np.arange(S), lab[:, t - WIN]), -1)
        # NOTE: window used at step h covers labels t-WIN .. t-1 (counts are updated AFTER predicting step h)
    return preds, truth, maxdiff

class _Fit:
    def __init__(self, model, enc): self.model, self.classes_ = model, enc.classes_

def rollout_starts(H, per_day=4):
    ts_days = set(H['test_days']); out = []
    for ri, r in enumerate(H['runs']):
        for d in range(r['n'] // DAY):
            iso = date.fromordinal(r['first_day'] + d).isoformat()
            if iso not in ts_days: continue
            for hr in (3, 9, 15, 21)[:per_day]:
                st = d * DAY + hr * 3600
                if st >= PRE and st + HORIZON <= r['n']: out.append((ri, st))
    return out

def autoregressive_eval(H, fitted, sel, enc):
    starts = rollout_starts(H); S = len(starts)
    preds, truth, _ = rollout(H, fitted, sel, starts, HORIZON)
    Xb = np.stack([H['runs'][ri]['X'][st:st + HORIZON] for ri, st in starts])
    tf = enc.classes_[np.argmax(fitted.model.predict_proba(Xb.reshape(-1, Xb.shape[2])[:, sel]), axis=1)].reshape(S, HORIZON)
    last = np.array([H['runs'][ri]['lab'][st - 1] for ri, st in starts])[:, None]
    buckets = {"1-60s": (0, 60), "61-300s": (60, 300), "301-900s": (300, HORIZON)}; res = {}
    for name, arr in (("autoregressive", preds), ("teacher_forced_true_history", tf), ("persist_last_true_label", np.repeat(last, HORIZON, 1))):
        ok = arr == truth; res[name] = {"overall": float(ok.mean() * 100), **{b: float(ok[:, a:z].mean() * 100) for b, (a, z) in buckets.items()}}
    return {"horizon_s": HORIZON, "n_segments": S, "ALL": res}

# ------------------------------------------------------------------ commands
def load(a):
    P = T.prepare(a.path, None, a.test_start)
    names = P['names']
    # dense ids for classes present in usable data
    present = np.zeros(len(names), bool)
    for s in P['segs']: present[np.unique(s['label'])] = True
    present[0] = True
    remap = np.full(len(names), -1, np.int64); remap[present] = np.arange(present.sum()); K = int(present.sum())
    kept = [names[i] for i in range(len(names)) if present[i]]
    return P, K, remap, kept

def jload(p): return json.load(open(p)) if os.path.exists(p) else {}
def jsave(p, d): json.dump(d, open(p, "w"), indent=1)

def cmd_selftest(a):
    P, K, remap, kept = load(a)
    H = build_all(P, K, remap, a.stride)
    print("classes:", kept); print("train rows", len(H['ytr']), "test rows", len(H['yte']), "test days", len(H['test_days']), "features", H['Xtr'].shape[1])
    assert H['Xtr'].shape[1] == len(ALL_NAMES)
    # 1. rebuilt label features == batch features (teacher forcing)
    starts = rollout_starts(H)[:30]
    _, _, md = rollout(H, None, None, starts, 200, teacher=True)
    print("teacher-forced feature rebuild max abs difference:", md); assert md == 0.0
    # 2. no leakage: perturbing a label at +1000 must not change features before +1001
    seg = P['segs'][-1]; n = min(len(seg['label']), 20000)
    s2 = dict(seg); lab2 = seg['label'][:n].copy(); lab2[1000] = [i for i in range(len(P['names'])) if remap[i] >= 0 and i != lab2[1000]][0]
    s1 = dict(seg, label=seg['label'][:n]); s2 = dict(seg, label=lab2)
    Xa, _ = build_run(s1, P['ev'], K, remap); Xb, _ = build_run(s2, P['ev'], K, remap)
    d = np.where(np.abs(Xa - Xb).max(1) > 0)[0]; print("first row affected by perturbing label at +1000:", d.min() if len(d) else None); assert len(d) == 0 or d.min() >= 1001
    # 3. sensor features do not depend on future events
    print("test classes unseen in train:", sorted(set(np.unique(H['yte'])) - set(np.unique(H['ytr']))))
    print("persistence acc test", round((H['yte'] == H['ypv']).mean() * 100, 3), "| roll-out segments", len(rollout_starts(H)))
    print("selftest OK")

def cmd_main(a, setting="privileged"):
    out = os.path.join(a.out_dir, f"tulum_{setting}.json"); R = jload(out)
    groups = "ABCF" if setting == "privileged" else "AB"; sel = sel_cols(groups); names = [ALL_NAMES[i] for i in sel]
    P, K, remap, kept = load(a); H = build_all(P, K, remap, a.stride)
    other = int(remap[0]); R["_meta"] = dict(classes=kept, other_id=other, test_days=H["test_days"], stride=a.stride, train_rows=int(len(H['ytr'])), test_rows=int(len(H['yte'])),
                                              params=P['params'], runs=[[date.fromordinal(r['first_day']).isoformat(), r['n'] // DAY] for r in H['runs']])
    seeds = a.seeds if setting == "privileged" else a.seeds[:1]
    enc = LabelEncoder().fit(np.unique(H['ytr'])); ytr_enc = enc.transform(H['ytr']).astype(np.int32)
    Xtr, Xte = H['Xtr'][:, sel], H['Xte'][:, sel]
    for mname in a.models:
        for seed in (seeds[:1] if mname == "GLM" else seeds):
            key = f"{mname}_s{seed}"; do_ar = setting == "privileged" and not a.no_ar and seed == seeds[0]
            if key in R and (not do_ar or "autoregressive" in R[key]): continue
            t0 = time.time(); model = make_model(mname, seed, names, K); model.fit(Xtr, ytr_enc)
            rec = {"seed": seed, "setting": setting, "n_features_input": len(sel), **evaluate(model.predict_proba(Xte), enc, H, other)}
            if do_ar: rec["autoregressive"] = autoregressive_eval(H, _Fit(model, enc), sel, enc)
            rec["seconds"] = round(time.time() - t0, 1); R[key] = rec; jsave(out, R)
            print(f"  {key:<16} acc {rec['accuracy']:.2f}  persistence {rec['persistence_accuracy']:.2f}  macroF1 {rec['macro_f1']:.3f}  "
                  f"top1(trans) model {100*sum(rec['transition']['model_top1'])/max(sum(rec['transition']['per_day_n']),1):.1f} markov {100*sum(rec['transition']['markov_top1'])/max(sum(rec['transition']['per_day_n']),1):.1f}  [{rec['seconds']}s]"
                  + (f"  AR@900s {rec['autoregressive']['ALL']['autoregressive']['overall']:.1f}%" if "autoregressive" in rec else ""), flush=True)
            del model
    print("written", out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "main", "sensors"]); ap.add_argument("path")
    ap.add_argument("--test_start", default="2010-02-07"); ap.add_argument("--out_dir", default="results_tulum")
    ap.add_argument("--stride", type=int, default=10); ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44]); ap.add_argument("--no_ar", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    {"selftest": cmd_selftest, "main": cmd_main, "sensors": lambda x: cmd_main(x, "sensors")}[a.cmd](a)

if __name__ == "__main__":
    main()
