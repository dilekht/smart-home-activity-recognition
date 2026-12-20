import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
F = json.load(open(sys.argv[1])); OUT = sys.argv[2]
M = ["GLM", "RandomForest", "XGBoost", "LightGBM"]; LAB = {"GLM": "GLM", "RandomForest": "RF", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
COL = {"GLM": "#2a78d6", "RandomForest": "#eb6834", "XGBoost": "#1baf7a", "LightGBM": "#6250d6"}
HAT = {"GLM": "", "RandomForest": "//", "XGBoost": "..", "LightGBM": "xx"}
INK, MUTE, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
# Fig 1: per-second accuracy vs persistence
fig, ax = plt.subplots(figsize=(5.4, 3.2))
vals = [F["acc_mean"][m] for m in M] + [F["persist_mean"]]; names = [LAB[m] for m in M] + ["Repeat previous\nlabel"]
cols = [COL[m] for m in M] + ["#9a9992"]; hat = [HAT[m] for m in M] + [""]
b = ax.bar(range(5), vals, color=cols, width=.62, edgecolor="white", linewidth=1)
for r, h in zip(b, hat): r.set_hatch(h)
for i, v in enumerate(vals): ax.text(i, v + .03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_ylim(97.5, 100.25); ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.set_ylabel("Per-second accuracy (%), mean of 4 splits"); style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_persec.png", dpi=300); plt.close(fig)
# Fig 2: transition accuracy vs Markov
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, key, tt, ylim in ((axs[0], "top1", "Top-1", 40), (axs[1], "top3", "Top-3", 70)):
    v = [F[key][m]["acc"] for m in M]; base = F[key]["GLM"]["base"]
    b = ax.bar(range(4), v, color=[COL[m] for m in M], width=.62, edgecolor="white", linewidth=1)
    for r, m in zip(b, M): r.set_hatch(HAT[m])
    ax.axhline(base, color=INK, ls="--", lw=1.2); ax.text(3.45, base + ylim * .015, f"Markov {base:.1f}", ha="right", va="bottom", fontsize=8.5, color=INK)
    for i, x in enumerate(v): ax.text(i, x + ylim * .012, f"{x:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([LAB[m] for m in M]); ax.set_ylim(0, ylim); ax.set_ylabel(f"{tt} transition accuracy (%)"); ax.set_title(tt, fontsize=9.5, color=INK, loc="left"); style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_transitions.png", dpi=300); plt.close(fig)
# Fig 3: three settings
S = F["settings"]; fig, ax = plt.subplots(figsize=(6.4, 3.3)); w = .19
groups = [("Privileged\n(true history)", "priv_acc"), ("Teacher-forced\n15-min roll-out", "tf"), ("Autoregressive\n15-min roll-out", "ar"), ("Sensor-only\n(no history)", "sens_acc")]
for j, m in enumerate(M):
    xs = np.arange(4) + (j - 1.5) * w; v = [S[m][k] for _, k in groups]
    b = ax.bar(xs, v, width=w, color=COL[m], edgecolor="white", linewidth=1, label=LAB[m])
    for r in b: r.set_hatch(HAT[m])
p15 = S["GLM"]["persist15"]; ax.hlines(p15, 1.5, 2.5, color=INK, ls="--", lw=1.2); ax.text(2.5, p15 + 1.2, f"persistence {p15:.1f}", ha="right", va="bottom", fontsize=8.5)
ax.set_xticks(range(4)); ax.set_xticklabels([g for g, _ in groups]); ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)"); style(ax)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.13), fontsize=8.5, handlelength=1.4)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_settings.png", dpi=300); plt.close(fig)
print("ok")
# ---- Figures 4-6 (ablation, lag/walk-forward, per-class F1); extra args: tables/facts.json and results dir
if len(sys.argv) > 4:
    T = json.load(open(sys.argv[3])); RESD = sys.argv[4]
    SPLN = ["A / R1", "A / R2", "B / R1", "B / R2"]
    # ablation
    fig, ax = plt.subplots(figsize=(6.4, 3.2)); groups = [("no_lag", "Lag features"), ("no_cross_resident", "Cross-resident"), ("no_conflict_risk", "Conflict-risk"), ("no_fpgrowth", "Rolling / patterns")]
    pc = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]; w = .2
    for j in range(4):
        xs = np.arange(4) + (j - 1.5) * w
        v = [T["ablation"][g][j][2] for g, _ in groups]; lo = [T["ablation"][g][j][2] - T["ablation"][g][j][3] for g, _ in groups]; hi = [T["ablation"][g][j][4] - T["ablation"][g][j][2] for g, _ in groups]
        ax.bar(xs, v, width=w, color=pc[j], edgecolor="white", label=SPLN[j]); ax.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor=INK, lw=.8, capsize=2)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([g for _, g in groups]); ax.set_ylabel("Change in accuracy when\ngroup is removed (points)"); style(ax)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.14), fontsize=8.5, handlelength=1.4)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ablation.png", dpi=300); plt.close(fig)
    # lag + walk-forward
    LG = json.load(open(f"{RESD}/aras_lagsens.json")); CV = json.load(open(f"{RESD}/aras_cv.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2)); ks = [1, 5, 30, 60, 300]; mk = ["o", "s", "^", "D"]
    for j, (h, r) in enumerate([("A", "R1"), ("A", "R2"), ("B", "R1"), ("B", "R2")]):
        axs[0].plot(range(5), [LG[f"{h}_{r}_k{k}"]["accuracy"] for k in ks], marker=mk[j], color=pc[j], lw=1.3, ms=4, label=SPLN[j])
        axs[1].plot(range(5), [CV[f"{h}_{r}_train{n}"]["accuracy"] for n in (5, 10, 15, 20, 25)], marker=mk[j], color=pc[j], lw=1.3, ms=4, label=SPLN[j])
    axs[0].set_xticks(range(5)); axs[0].set_xticklabels(ks); axs[0].set_xlabel("Lag window $k$ (s)"); axs[0].set_ylabel("Accuracy (%)"); axs[0].set_title("Lag-window sensitivity", fontsize=9.5, loc="left")
    axs[1].set_xticks(range(5)); axs[1].set_xticklabels([5, 10, 15, 20, 25]); axs[1].set_xlabel("Training days"); axs[1].set_title("Walk-forward validation", fontsize=9.5, loc="left")
    for a in axs: style(a)
    axs[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_lagcv.png", dpi=300); plt.close(fig)
    # per-class F1 heat map (GLM, seed 42, privileged history)
    P = json.load(open(f"{RESD}/aras_main_privileged.json")); names = {}
    for ln in open(sys.argv[5]):
        p = [x.strip() for x in ln.replace("\\\\", "").split("&")]
        if len(p) >= 2 and p[0].isdigit(): names[p[0]] = p[1]
    ids = [str(i) for i in range(1, 28)]; M2 = np.full((27, 4), np.nan)
    for j, (h, r) in enumerate([("A", "R1"), ("A", "R2"), ("B", "R1"), ("B", "R2")]):
        d = P[f"{h}_GLM_s42"][r]["per_class_f1"]
        for i, k in enumerate(ids):
            if k in d: M2[i, j] = d[k]
    fig, ax = plt.subplots(figsize=(4.6, 6.4)); im = ax.imshow(M2, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    for i in range(27):
        for j in range(4):
            if not np.isnan(M2[i, j]): ax.text(j, i, f"{M2[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M2[i, j] > .6 else INK)
            else: ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=MUTE)
    ax.set_xticks(range(4)); ax.set_xticklabels(SPLN); ax.set_yticks(range(27)); ax.set_yticklabels([f"{k} {names.get(k, '')}" for k in ids], fontsize=7.5)
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_f1class.png", dpi=300); plt.close(fig)
    print("ok2")
