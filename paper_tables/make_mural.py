"""MuRAL replication tables. Usage: python make_mural.py mural_results.json OUT_DIR
All numbers come from the pipeline JSON (session-block bootstrap, 5000 resamples, Holm over each model's comparisons)."""
import json, sys, os
R = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
P, S = R["results"]["privileged"], R["results"]["sensors"]
MODELS = ["GLM", "RandomForest", "LightGBM"]; MS = {"GLM": "GLM", "RandomForest": "RF", "LightGBM": "LightGBM"}
pc = lambda x: f"{100*x:.1f}"
sg = lambda x: f"{100*x:+.1f}".replace("-", "$-$")
def val(res, m, k):
    d = res["models"][m]["summary"][k]; return d["mean"], d["sd"]
def cell(res, m, k, sd=False):
    v, s = val(res, m, k)
    return pc(v) + (f" $\\pm$ {100*s:.1f}" if (sd and s is not None) else "")
def w(name, s): open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write(s)
facts = {"n_trans": P["markov"]["n_trans"], "n_trans_noother": P["markov"]["n_trans_noother"], "n_scored": P["markov"]["n_scored"],
         "persistence": P["markov"]["persistence_acc"], "markov": P["markov"], "priv": {}, "sens": {}, "boot_priv": {}, "boot_sens": {}}
# ---- Table 1: transition accuracy
def panel(sfx, n, label):
    mk = P["markov"]
    rows = [f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{label} ($n={n}$)}}}} \\\\",
            f"Markov (history only) & {pc(mk['raw1_trans'+sfx])} & --- & {pc(mk['raw3_trans'+sfx])} & --- & --- & --- \\\\"]
    for m in MODELS:
        rows.append(f"{MS[m]} & {cell(P,m,'raw1_trans'+sfx,True)} & {cell(P,m,'ca1_trans'+sfx)} & {cell(P,m,'raw3_trans'+sfx,True)} & {cell(P,m,'ca3_trans'+sfx)} & "
                    f"{cell(S,m,'raw1_trans'+sfx,True)} & {cell(S,m,'raw3_trans'+sfx,True)} \\\\")
    return "\n".join(rows)
w("tab_mural_trans", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Privileged history} & \\multicolumn{2}{c}{Sensor-only} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
  "Model & Raw top-1 & CA top-1 & Raw top-3 & CA top-3 & Raw top-1 & Raw top-3 \\\\\n\\midrule\n"
  + panel("", facts["n_trans"], "All transitions") + "\n\\midrule\n" + panel("_noother", facts["n_trans_noother"], "Excluding transitions into or out of \\texttt{others}") + "\n\\bottomrule\n\\end{tabular}\n")
# ---- Table 2: deltas vs Markov (two panels, 5 columns)
def ci(b): return f"\\shortstack{{{sg(b['delta'])}\\\\ {{[{sg(b['lo'])}, {sg(b['hi'])}]}}}}"
rows = ["\\multicolumn{5}{@{}l}{\\textit{Privileged history}} \\\\"]
for m in MODELS:
    bp = P["models"][m]["bootstrap_vs_markov"]; facts["boot_priv"][m] = bp
    rows.append(f"{MS[m]} & {ci(bp['raw1_vs_markov1'])} & {ci(bp['ca1_vs_markov1'])} & {ci(bp['raw3_vs_markov3'])} & {ci(bp['ca3_vs_markov3'])} \\\\")
rows += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Sensor-only}} \\\\"]
for m in MODELS:
    bs = S["models"][m]["bootstrap_vs_markov"]; facts["boot_sens"][m] = bs
    rows.append(f"{MS[m]} & {ci(bs['raw1_vs_markov1'])} & --- & {ci(bs['raw3_vs_markov3'])} & --- \\\\")
allp = [b["p_holm"] for m in MODELS for b in list(P["models"][m]["bootstrap_vs_markov"].values()) + list(S["models"][m]["bootstrap_vs_markov"].values())]
facts["max_holm_p"] = max(allp)
w("tab_mural_delta", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nModel & Raw top-1 & CA top-1 & Raw top-3 & CA top-3 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# ---- Table 3: settings
rows = []
for m in MODELS:
    ar = P["models"][m]["autoregressive"]
    facts["priv"][m] = {k: val(P, m, k)[0] for k in P["models"][m]["summary"] if P["models"][m]["summary"][k]}
    facts["sens"][m] = {k: val(S, m, k)[0] for k in S["models"][m]["summary"] if S["models"][m]["summary"][k]}
    facts["priv"][m]["ar"] = {k: v for k, v in ar.items()}
    rows.append(f"{MS[m]} & {cell(P,m,'raw1_event_acc',True)} & {pc(ar['raw1_event_acc'])} & {pc(ar['raw1_trans'])} & {pc(ar['raw3_trans'])} & {cell(S,m,'raw1_event_acc',True)} \\\\")
pers = pc(facts["persistence"])
w("tab_mural_settings", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & \\multicolumn{1}{c}{Privileged} & \\multicolumn{3}{c}{Autoregressive roll-out} & Sensor-only \\\\\n\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-6}\n"
  "Model & Event acc. & Event acc. & Trans. top-1 & Trans. top-3 & Event acc. \\\\\n\\midrule\n"
  f"Persistence & {pers} & {pers} & --- & --- & --- \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(facts, open(f"{OUT}/facts_mural.json", "w"), indent=1, default=float)
for n in ("tab_mural_trans", "tab_mural_delta", "tab_mural_settings"): print(open(f"{OUT}/{n}.tex").read())
print("max holm p", facts["max_holm_p"])
