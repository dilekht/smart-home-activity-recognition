"""Generate every results table of the revised manuscript from the result JSONs.
Usage: python make_tables.py RES_DIR ARAS_DIR PACK_DIR OUT_DIR
Statistics: day-block bootstrap over the 8 test days. With 8 days there are only
C(15,8)=6435 distinct resamples, so the bootstrap distribution is enumerated
exactly (multinomial weights) instead of Monte-Carlo sampled. Holm correction
over the 12 GLM/RF/XGBoost x house x resident cells of each metric family (confirmatory); LightGBM, whose configuration was selected using test-day accuracy, is exploratory with Holm over its own 4 cells."""
import json, sys, os, re, math
import numpy as np
RES, ARAS, PACK, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, PACK)
P = json.load(open(f"{RES}/main_privileged.json")); S = json.load(open(f"{RES}/main_sensors.json"))
AB = json.load(open(f"{RES}/ablation.json")); LG = json.load(open(f"{RES}/lagsens.json")); CV = json.load(open(f"{RES}/cv.json"))
AU = json.load(open(f"{RES}/audit.json"))
MODELS = ["GLM", "RandomForest", "XGBoost", "LightGBM"]; MS = {"GLM": "GLM", "RandomForest": "RF", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
SPL = [("A", "R1"), ("A", "R2"), ("B", "R1"), ("B", "R2")]
SN = {("A", "R1"): "A / R1", ("A", "R2"): "A / R2", ("B", "R1"): "B / R1", ("B", "R2"): "B / R2"}
facts = {}

def runs(R, h, m): return [R[k] for k in R if k.startswith(f"{h}_{m}_s")]
def tc(R, h, m, r, key): return np.mean([x[r]["transition"][key] for x in runs(R, h, m)], axis=0)

_cache = {}
def comps(D):
    if D in _cache: return _cache[D]
    out = []
    def rec(i, left, cur):
        if i == D - 1: out.append(cur + [left]); return
        for c in range(left + 1): rec(i + 1, left - c, cur + [c])
    rec(0, D, []); C = np.array(out, float)
    lw = math.lgamma(D + 1) - np.array([sum(math.lgamma(c + 1) for c in row) for row in C]) - D * math.log(D)
    _cache[D] = (C, np.exp(lw)); return _cache[D]
def wq(x, w, q):
    o = np.argsort(x); x = x[o]; w = w[o]; cw = np.cumsum(w) / w.sum()
    return x[min(np.searchsorted(cw, q), len(x) - 1)]
def exact(a, b, n):
    """pooled (sum a - sum b)/sum n * 100 over resampled days; returns point, CI, two-sided bootstrap p."""
    C, w = comps(len(n)); N = C @ n; ok = N > 0
    d = ((C @ a - C @ b) / np.where(ok, N, 1) * 100)[ok]; w = w[ok] / w[ok].sum()
    p = 2 * min(w[d <= 1e-12].sum(), w[d >= -1e-12].sum())
    return (a.sum() - b.sum()) / n.sum() * 100, (wq(d, w, .025), wq(d, w, .975)), min(1.0, p)
def holm(p):
    p = np.array(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1, run)
    return adj
def ptxt(x): return f"{x:.1f}"
def sg(x): return f"{x:+.1f}".replace("-", "$-$")
def write(name, s): open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write(s)

# ---------------------------------------------------------------- per-second
def perseconds():
    acc = {m: [] for m in MODELS}; f1 = {m: [] for m in MODELS}; pers = []
    rows_a, rows_f = [], []
    for h, r in SPL:
        pe = runs(P, h, "GLM")[0][r]["persistence_accuracy"]; pers.append(pe)
        ra = [SN[(h, r)], f"{pe:.2f}"]; rf = [SN[(h, r)]]
        for m in MODELS:
            v = runs(P, h, m); a = np.array([x[r]["accuracy"] for x in v]); f = np.array([x[r]["macro_f1"] for x in v])
            acc[m].append(a.mean()); f1[m].append(f.mean())
            sd = lambda z: (z.std(ddof=1) if len(z) > 1 else None)
            ra.append(f"{a.mean():.2f}" + (f" $\\pm$ {sd(a):.2f}" if sd(a) is not None else "")); rf.append(f"{f.mean():.3f}" + (f" $\\pm$ {sd(f):.3f}" if sd(f) is not None else ""))
        rows_a.append(ra); rows_f.append(rf)
    rows_a.append(["Mean", f"{np.mean(pers):.2f}"] + [f"{np.mean(acc[m]):.2f}" for m in MODELS]); rows_f.append(["Mean"] + [f"{np.mean(f1[m]):.3f}" for m in MODELS])
    facts["acc_mean"] = {m: float(np.mean(acc[m])) for m in MODELS}; facts["f1_mean"] = {m: float(np.mean(f1[m])) for m in MODELS}; facts["persist_mean"] = float(np.mean(pers))
    hdr = " & ".join(["House / Res.", "Persistence"] + [MS[m] for m in MODELS]) + " \\\\\n\\midrule\n"
    body = "\n".join(" & ".join(r) + " \\\\" + ("\n\\midrule" if r[0] == "B / R2" else "") for r in rows_a)
    write("tab_persec", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n" + hdr + body + "\n\\bottomrule\n\\end{tabular}\n")
    hdr = " & ".join(["House / Res."] + [MS[m] for m in MODELS]) + " \\\\\n\\midrule\n"
    body = "\n".join(" & ".join(r) + " \\\\" + ("\n\\midrule" if r[0] == "B / R2" else "") for r in rows_f)
    write("tab_f1", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n" + hdr + body + "\n\\bottomrule\n\\end{tabular}\n")
perseconds()

# ---------------------------------------------------------------- transitions
def trans_table(name, ka, kb, R=P, label=""):
    cells = []
    for h, r in SPL:
        for m in MODELS:
            n = tc(R, h, m, r, "per_day_n") - tc(R, h, m, r, "n_unknown_excluded") * 0  # scored transitions per day
            a = tc(R, h, m, r, ka); b = tc(R, h, m, r, kb)
            pt, ci, p = exact(a, b, n)
            wins = int(np.sum((a / np.maximum(n, 1) > b / np.maximum(n, 1)) & (n > 0))); loses = int(np.sum((a / np.maximum(n, 1) < b / np.maximum(n, 1)) & (n > 0)))
            cells.append(dict(h=h, r=r, m=m, n=n, acc=a.sum() / n.sum() * 100, base=b.sum() / n.sum() * 100, d=pt, ci=ci, p=p, wins=wins, loses=loses, nd=int((n > 0).sum())))
    # Confirmatory family: GLM, RF, XGBoost (12 cells). LightGBM (selection exposure to the test days) is exploratory: Holm over its own 4 cells.
    main_i = [i for i, c in enumerate(cells) if c["m"] != "LightGBM"]; lg_i = [i for i, c in enumerate(cells) if c["m"] == "LightGBM"]
    for idx in (main_i, lg_i):
        for i, q in zip(idx, holm([cells[i]["p"] for i in idx])): cells[i]["holm"] = q
    lines = []
    for i, c in enumerate(cells):
        first = (i % 4 == 0)
        lab = f"\\multirow{{4}}{{*}}{{{SN[(c['h'], c['r'])]}}}" if first else ""
        ntr = f"\\multirow{{4}}{{*}}{{{int(c['n'].sum())}}}" if first else ""
        bs = f"\\multirow{{4}}{{*}}{{{c['base']:.1f}}}" if first else ""
        star = (("$^{\\ddagger}$" if c["m"] == "LightGBM" else "$^{*}$") if c["holm"] < .05 else "")
        lines.append(f"{lab} & {ntr} & {MS[c['m']]} & {c['acc']:.1f} & {bs} & {sg(c['d'])} [{sg(c['ci'][0])}, {sg(c['ci'][1])}]{star} \\\\" + ("\n\\midrule" if i % 4 == 3 and i < 15 else ""))
    write(name, "\\begin{tabular}{@{}llrrrl@{}}\n\\toprule\nHouse / Res. & Trans. & Model & Model (\\%) & Markov (\\%) & $\\Delta$ [95\\% CI] (pp) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return cells
c1 = trans_table("tab_trans1", "model_top1", "markov_top1")
c3 = trans_table("tab_trans3", "model_top3", "markov_top3")
cc1 = trans_table("tab_ca1", "changeaware_top1", "markov_top1")
cc3 = trans_table("tab_ca3", "changeaware_top3", "markov_top3")
def summ(cells, tag):
    d = {}
    for m in MODELS:
        cm = [c for c in cells if c["m"] == m]
        d[m] = dict(acc=float(np.mean([c["acc"] for c in cm])), base=float(np.mean([c["base"] for c in cm])), sig=int(sum(c["holm"] < .05 for c in cm)),
                    sig_neg=int(sum((c["holm"] < .05) and c["d"] < 0 for c in cm)), sig_pos=int(sum((c["holm"] < .05) and c["d"] > 0 for c in cm)))
    d["markov_days_win"] = [(c["h"], c["r"], c["m"], c["loses"], c["wins"], c["nd"]) for c in cells]
    facts[tag] = d
for cells, tag in ((c1, "top1"), (c3, "top3"), (cc1, "ca_top1"), (cc3, "ca_top3")): summ(cells, tag)
facts["n_transitions"] = {f"{h}_{r}": int(c["n"].sum()) for h, r in SPL for c in [next(x for x in c1 if x["h"] == h and x["r"] == r)]}
facts["pred_prev_frac"] = {m: float(np.mean([np.sum(tc(P, h, m, r, "model_predicts_previous")) / np.sum(tc(P, h, m, r, "per_day_n")) for h, r in SPL])) for m in MODELS}

# ---------------------------------------------------------------- settings
def settings():
    rows = []
    ar = {m: {"ar": [], "tf": [], "pl": []} for m in MODELS}
    for m in MODELS:
        pa = np.mean([np.mean([x[r]["accuracy"] for x in runs(P, h, m)]) for h, r in SPL])
        sa = np.mean([np.mean([x[r]["accuracy"] for x in runs(S, h, m)]) for h, r in SPL])
        sf = np.mean([np.mean([x[r]["macro_f1"] for x in runs(S, h, m)]) for h, r in SPL])
        pf = np.mean([np.mean([x[r]["macro_f1"] for x in runs(P, h, m)]) for h, r in SPL])
        for h, r in SPL:
            for x in runs(P, h, m):
                if "autoregressive" not in x: continue
                a = x["autoregressive"][r]
                ar[m]["ar"].append(a["autoregressive"]["overall"]); ar[m]["tf"].append(a["teacher_forced_true_history"]["overall"]); ar[m]["pl"].append(a["persist_last_true_label"]["overall"])
        # sensor-only transition top1 and Markov
        st1 = np.mean([np.sum(tc(S, h, m, r, "model_top1")) / np.sum(tc(S, h, m, r, "per_day_n")) * 100 for h, r in SPL])
        rows.append((m, pa, pf, np.mean(ar[m]["tf"]), np.mean(ar[m]["ar"]), np.mean(ar[m]["pl"]), sa, sf, st1))
    facts["settings"] = {r[0]: dict(priv_acc=r[1], priv_f1=r[2], tf=r[3], ar=r[4], persist15=r[5], sens_acc=r[6], sens_f1=r[7], sens_t1=r[8]) for r in rows}
    body = "\n".join(f"{MS[r[0]]} & {r[1]:.2f} & {r[3]:.1f} & {r[4]:.1f} & {r[5]:.1f} & {r[6]:.1f} & {r[7]:.3f} & {r[8]:.1f} \\\\" for r in rows)
    write("tab_settings", "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{1}{c}{Privileged} & \\multicolumn{3}{c}{15-min roll-outs} & \\multicolumn{3}{c}{Sensor-only} \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nModel & Acc. & Teacher-forced & Autoregr. & Persist. & Acc. & Macro-F1 & Trans. top-1 \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")
settings()

# ---------------------------------------------------------------- ablation / lag / cv (GLM, stride-10 training)
def paired(key_a, key_b, D):
    n = np.array(D[key_a]["per_day_n"], float); a = np.array(D[key_a]["per_day_correct"], float); b = np.array(D[key_b]["per_day_correct"], float)
    return exact(a, b, n)
def ablation():
    cond = [("no_lag", "Lag features (C)"), ("no_cross_resident", "Cross-resident (D)"), ("no_conflict_risk", "Conflict risk (E)"), ("no_fpgrowth", "Rolling-window pattern statistics (F)")]
    allc = []
    for c, _ in cond:
        for h, r in SPL: allc.append((c, h, r, paired(f"{h}_{r}_full", f"{h}_{r}_{c}", AB)))
    ph = holm([x[3][2] for x in allc]); idx = 0; lines = []
    full = {(h, r): AB[f"{h}_{r}_full"]["accuracy"] for h, r in SPL}
    lines.append("Full model (60 features) & " + " & ".join(f"{full[s]:.2f}" for s in SPL) + " \\\\\n\\midrule")
    facts["ablation"] = {}
    for c, lab in cond:
        cells = []
        for h, r in SPL:
            pt, ci, p = allc[idx][3]; star = "$^{*}$" if ph[idx] < .05 else ""; idx += 1
            cells.append(f"\\shortstack{{{sg(-pt)}{star}\\\\ {{[{sg(-ci[1])}, {sg(-ci[0])}]}}}}")
            facts["ablation"].setdefault(c, []).append((h, r, -pt, -ci[1], -ci[0], bool(ph[idx - 1] < .05)))
        lines.append(f"$-$ {lab} & " + " & ".join(cells) + " \\\\")
    so = [AB[f"{h}_{r}_sensors_only"]["accuracy"] for h, r in SPL]; facts["ablation"]["sensors_only_acc"] = so
    lines.append("\\midrule\nRaw sensors only (20 binary sensors) & " + " & ".join(f"{AB[f'{h}_{r}_sensors_only']['accuracy']:.2f}" for h, r in SPL) + " \\\\")
    write("tab_ablation", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & A / R1 & A / R2 & B / R1 & B / R2 \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
ablation()
def lag():
    ks = [1, 5, 30, 60, 300]; lines = []; facts["lag"] = {}
    for k in ks:
        vals = [LG[f"{h}_{r}_k{k}"]["accuracy"] for h, r in SPL]
        facts["lag"][k] = float(np.mean(vals)); lines.append(f"{k} & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {np.mean(vals):.2f} \\\\")
    write("tab_lag", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n$k$ (s) & A / R1 & A / R2 & B / R1 & B / R2 & Mean \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
lag()
def cv():
    ts = [5, 10, 15, 20, 25]; lines = []; facts["cv"] = {}
    for h, r in SPL:
        v = [CV[f"{h}_{r}_train{t}"]["accuracy"] for t in ts]
        facts["cv"][f"{h}_{r}"] = (float(np.mean(v)), float(np.std(v, ddof=1)))
        lines.append(f"{SN[(h, r)]} & " + " & ".join(f"{x:.2f}" for x in v) + f" & {np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f} \\\\")
    write("tab_cv", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{5}{c}{Training days (test = next 5 days)} & Mean $\\pm$ SD \\\\\n\\cmidrule(lr){2-6}\n & 5 & 10 & 15 & 20 & 25 & \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
cv()

# ---------------------------------------------------------------- data audit + conflict prevalence from raw data
def audit():
    import paper_features as pf
    DAY = 86400; lines = []; facts["audit"] = {}
    for tag, hn in (("A", "House A"), ("B", "House B")):
        a = AU[tag]; days = a["days"]
        d = os.path.join(ARAS, hn); fs = sorted([f for f in os.listdir(d) if re.fullmatch(r"DAY_\d+\.txt", f)], key=lambda f: int(re.findall(r"\d+", f)[0]))
        arr = np.vstack([np.loadtxt(os.path.join(d, f), dtype=np.int64) for f in fs]); te = arr[-8 * DAY:]; tr = arr[300:-8 * DAY]
        z = [x["all_zero_sensor_rows_pct"] for x in days]
        unseen = {rn: int(np.sum(~np.isin(te[:, c], np.unique(tr[:, c])))) for rn, c in (("R1", 20), ("R2", 21))}
        const = {rn: [i + 1 for i, x in enumerate(days) if x[f"{rn}_constant_day"]] for rn in ("R1", "R2")}
        trn = {rn: sum(x[f"{rn}_transitions"] for x in days) for rn in ("R1", "R2")}
        a1, a2 = te[:, 20], te[:, 21]
        sev = np.array([pf.CONFLICT_SEVERITY.get((int(x), int(y)), 0) for x, y in zip(a1, a2)])
        facts["audit"][tag] = dict(files=a["files"], rows=sum(x["rows"] for x in days), zero_mean=float(np.mean(z)), zero_max=float(np.max(z)), zero_min=float(np.min(z)), const=const, unseen=unseen, trans=trn,
                                   label_min=min(x["label_min"] for x in days), label_max=max(x["label_max"] for x in days), nan=0, conflict_pct=float((sev > 0).mean() * 100), conflict_rows=int((sev > 0).sum()),
                                   sev={int(s): int((sev == s).sum()) for s in (1, 2, 3)})
        lines.append(f"{hn} & {a['files']} & {sum(x['rows'] for x in days):,} & {np.mean(z):.1f} ({np.min(z):.1f}--{np.max(z):.1f}) & {trn['R1']} / {trn['R2']} & {', '.join(map(str, const['R2'])) or '--'} & {unseen['R1']} / {unseen['R2']} \\\\".replace(",", "{,}"))
    write("tab_audit", "\\begin{tabular}{@{}lrrcccc@{}}\n\\toprule\nHouse & Days & Rows & \\shortstack{All-zero sensor\\\\rows, \\% (range)} & \\shortstack{Transitions\\\\R1 / R2} & \\shortstack{Constant\\\\days (R2)} & \\shortstack{Unseen test\\\\rows R1 / R2} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
audit()
json.dump(facts, open(f"{OUT}/facts.json", "w"), indent=1, default=float)
print("done", list(facts.keys()))
