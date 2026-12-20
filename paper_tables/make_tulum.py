"""Tulum replication tables. Usage: python make_tulum.py RES_DIR OUT_DIR
Statistics: day-block bootstrap over the 31 test days (Monte-Carlo, B=20000, seed 0), Holm over the 4 models of each table."""
import json, sys, os
import numpy as np
RES, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
P = json.load(open(f"{RES}/tulum_privileged.json")); S = json.load(open(f"{RES}/tulum_sensors.json"))
MODELS = ["GLM", "RandomForest", "XGBoost", "LightGBM"]; MS = {"GLM": "GLM", "RandomForest": "RF", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
ND = len(P["_meta"]["test_days"]); B = 20000
rng = np.random.default_rng(0); IDX = rng.integers(0, ND, size=(B, ND))
facts = {}
def runs(R, m): return [R[k] for k in R if k.startswith(f"{m}_s")]
def tc(R, m, sub, key): return np.mean([x[sub][key] for x in runs(R, m)], axis=0)
def boot(a, b, n):
    """pooled (sum a - sum b)/sum n *100; CI and two-sided bootstrap p (day-block resampling, same resamples for every call)"""
    A, Bb, N = a[IDX].sum(1), b[IDX].sum(1), n[IDX].sum(1); ok = N > 0
    d = ((A - Bb) / np.where(ok, N, 1) * 100)[ok]
    p = (2 * min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)
    return (a.sum() - b.sum()) / n.sum() * 100, (np.quantile(d, .025), np.quantile(d, .975)), min(1.0, p)
def holm(p):
    p = np.array(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1, run)
    return adj
sg = lambda x: f"{x:+.1f}".replace("-", "$-$")
sg2 = lambda x: f"{x:+.2f}".replace("-", "$-$")
def write(name, s): open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write(s)

# ---------- Table 1: per-second accuracy vs persistence (privileged)
n = np.array(P["GLM_s42"]["per_day_n"], float); tn = np.array(P["GLM_s42"]["transition"]["per_day_n"], float)
pers_corr = n - tn; pers = pers_corr.sum() / n.sum() * 100
rows, cells = [], []
for m in MODELS:
    v = runs(P, m); acc = np.array([x["accuracy"] for x in v]); f1 = np.array([x["macro_f1"] for x in v])
    a = np.mean([x["per_day_correct"] for x in v], axis=0); pt, ci, p = boot(a, pers_corr, n)
    cells.append(dict(m=m, acc=acc.mean(), sd=acc.std(ddof=1) if len(acc) > 1 else None, f1=f1.mean(), f1sd=f1.std(ddof=1) if len(f1) > 1 else None, d=pt, ci=ci, p=p,
                      days_below=int(np.sum(a < pers_corr)), days_above=int(np.sum(a > pers_corr))))
for c, q in zip(cells, holm([c["p"] for c in cells])): c["holm"] = q
for c in cells:
    star = "$^{*}$" if c["holm"] < .05 else ""
    sd = f" $\\pm$ {c['sd']:.2f}" if c["sd"] is not None else ""; fs = f" $\\pm$ {c['f1sd']:.3f}" if c["f1sd"] is not None else ""
    rows.append(f"{MS[c['m']]} & {c['acc']:.2f}{sd} & {c['f1']:.3f}{fs} & {sg2(c['d'])} [{sg2(c['ci'][0])}, {sg2(c['ci'][1])}]{star} & {c['days_below']}/{ND - c['days_below'] - c['days_above']}/{c['days_above']} \\\\")
write("tab_tulum_persec", f"\\begin{{tabular}}{{@{{}}lcccc@{{}}}}\n\\toprule\nModel & Accuracy (\\%) & Macro-F1 & $\\Delta$ vs.\\ persistence [95\\% CI] (pp) & Days below/tie/above \\\\\n\\midrule\nPersistence & {pers:.2f} & --- & --- & --- \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\botrule\n\\end{tabular}\n")
facts["persistence_acc"] = pers; facts["persec"] = {c["m"]: {k: (None if v is None else float(v) if not isinstance(v, tuple) else [float(x) for x in v]) for k, v in c.items() if k != "m"} for c in cells}

# ---------- Table 2: transition-level
def trans_panel(R, sub):
    out = []
    for m in MODELS:
        nn = tc(R, m, sub, "per_day_n"); g = lambda k: tc(R, m, sub, k)
        pc = lambda k: g(k).sum() / nn.sum() * 100
        d = dict(m=m, n=int(nn.sum()), raw1=pc("model_top1"), ca1=pc("changeaware_top1"), mk1=pc("markov_top1"), raw3=pc("model_top3"), ca3=pc("changeaware_top3"), mk3=pc("markov_top3"),
                 prev=pc("model_predicts_previous"))
        for key, (ka, kb) in dict(dr1=("model_top1", "markov_top1"), dc1=("changeaware_top1", "markov_top1"), dr3=("model_top3", "markov_top3"), dc3=("changeaware_top3", "markov_top3")).items():
            d[key] = boot(g(ka), g(kb), nn)
        out.append(d)
    for key in ("dr1", "dc1", "dr3", "dc3"):
        ph = holm([c[key][2] for c in out])
        for c, q in zip(out, ph): c[key] = (*c[key], q)
    return out
def mark(t, sym): return sym if t[3] < .05 else ""
def tabrow(c):
    return (f"{MS[c['m']]} & {c['raw1']:.1f}{mark(c['dr1'], '$^{\\dagger}$')} & {c['ca1']:.1f}{mark(c['dc1'], '$^{*}$')} & {c['mk1']:.1f} & "
            f"{c['raw3']:.1f}{mark(c['dr3'], '$^{\\dagger}$')} & {c['ca3']:.1f}{mark(c['dc3'], '$^{*}$')} & {c['mk3']:.1f} & {c['prev']:.0f} \\\\")
def trans_table(name, R):
    allp = trans_panel(R, "transition"); act = trans_panel(R, "transition_no_other")
    body = f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{All transitions ($n={allp[0]['n']}$)}}}} \\\\\n" + "\n".join(tabrow(c) for c in allp)
    body += f"\n\\midrule\n\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{Activity-to-activity transitions only ($n={act[0]['n']}$)}}}} \\\\\n" + "\n".join(tabrow(c) for c in act)
    write(name, "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Top-1 (\\%)} & \\multicolumn{3}{c}{Top-3 (\\%)} & \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nModel & Raw & Change-aware & Markov & Raw & Change-aware & Markov & Pred.\\ prev. (\\%) \\\\\n\\midrule\n" + body + "\n\\botrule\n\\end{tabular}\n")
    return allp, act
allp, act = trans_table("tab_tulum_trans", P)
sall, sact = trans_table("tab_tulum_trans_sens", S)
def pk(v): return [float(v[0]), [float(x) for x in v[1]], float(v[2]), float(v[3])]
def pack(cs): return {c["m"]: {k: (pk(v) if isinstance(v, tuple) else v) for k, v in c.items() if k != "m"} for c in cs}
facts["trans_priv_all"], facts["trans_priv_act"], facts["trans_sens_all"], facts["trans_sens_act"] = pack(allp), pack(act), pack(sall), pack(sact)

# ---------- Table 3: settings
rows = []; facts["settings"] = {}
for m in MODELS:
    pv = runs(P, m); sv = runs(S, m)[0]
    ar = [x["autoregressive"]["ALL"] for x in pv if "autoregressive" in x][0]
    s_t1 = sv["transition"]["model_top1"]; s_n = sv["transition"]["per_day_n"]
    d = dict(priv=np.mean([x["accuracy"] for x in pv]), tf=ar["teacher_forced_true_history"]["overall"], ar=ar["autoregressive"]["overall"], pl=ar["persist_last_true_label"]["overall"],
             sacc=sv["accuracy"], sf1=sv["macro_f1"], st1=100 * sum(s_t1) / sum(s_n))
    facts["settings"][m] = d
    rows.append(f"{MS[m]} & {d['priv']:.2f} & {d['tf']:.1f} & {d['ar']:.1f} & {d['pl']:.1f} & {d['sacc']:.1f} & {d['sf1']:.3f} & {d['st1']:.1f} \\\\")
write("tab_tulum_settings", "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{1}{c}{Privileged} & \\multicolumn{3}{c}{15-min roll-outs} & \\multicolumn{3}{c}{Sensor-only} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nModel & Acc. & Teacher-forced & Autoregr. & Persist. & Acc. & Macro-F1 & Trans. top-1 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\botrule\n\\end{tabular}\n")
facts["n_roll_segments"] = P["XGBoost_s42"]["autoregressive"]["n_segments"]
json.dump(facts, open(f"{OUT}/facts_tulum.json", "w"), indent=1)
print(open(f"{OUT}/tab_tulum_persec.tex").read()); print(open(f"{OUT}/tab_tulum_trans.tex").read()); print(open(f"{OUT}/tab_tulum_trans_sens.tex").read()); print(open(f"{OUT}/tab_tulum_settings.tex").read())
