#!/usr/bin/env python3
"""
paper_features.py — Full 60-feature reconstruction matching the paper's
documented methodology (Section 3.2, Table 3), plus EXACT model
hyperparameters (Section 3.4), for literal Table 7 reproduction.

This is a SEPARATE module from common.py (which covers the earlier,
partial 37-feature exploratory verification). This module aims for a
faithful reconstruction of what the original submission actually did,
including its flaws, so we can:

  1. Attempt to reproduce Table 7's numbers using the LEAKY methodology
     Reviewer 1 correctly flagged (Groups D/E built from CURRENT
     activities a_t, and backward-fill at day boundaries) -- if this
     reproduces Table 7 closely, it confirms leakage (not just
     persistence) explains the near-100% ensemble numbers.
  2. Re-run with the CORRECTED causal methodology (Groups D/E at t-1,
     forward-fill) to get defensible numbers for the response letter.

Toggle between the two with `leak_mode` and `fill_mode` parameters on
build_features_60().

IMPORTANT CAVEATS (documented, not hidden):
  - Activity priority/noise-tolerance/category values: the paper's
    Table 2 gives only 8 of 27 activities explicitly. The remaining 19
    are OUR reasonable reconstruction (marked below), not the paper's
    values -- we don't have access to those.
  - Conflict severity matrix: Table 4 states totals (4 NOISE-high,
    2 RESOURCE-high, 6 DISTRACTION-medium, 4 DISTRACTION-low = 16 pairs)
    but only gives ONE representative example per category. We have 11
    concrete pairs (confirmed by the paper's fig7-equivalent figure);
    the remaining 5 are unspecified by the paper. Our conflict-derived
    features (conflict severity, TVConflictRisk) will UNDERCOUNT
    conflicts relative to the true original matrix. This is a known,
    documented limitation -- flag it in any write-up.
"""
import numpy as np
from pathlib import Path

from common import ACTIVITY_NAMES, GOING_OUT_CODE, get_episode_ids  # reuse

# ─────────────────────────────────────────────────────────────────────────
# Activity metadata: priority / noise tolerance / category
# Values marked [PAPER] are from Table 2 exactly. All others are OUR
# reasonable reconstruction (documented above) -- NOT published by the
# paper's authors.
# ─────────────────────────────────────────────────────────────────────────
ACTIVITY_PRIORITY = {
    2: 1,   # [PAPER] Going Out
    11: 5,  # [PAPER] Sleeping
    16: 4,  # [PAPER] Napping
    12: 2,  # [PAPER] Watching TV
    13: 4,  # [PAPER] Studying
    14: 4,  # [PAPER] Having Shower
    15: 5,  # [PAPER] Toileting
    18: 3,  # [PAPER] Reading Book
    # reconstructed (not published):
    1: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 2, 10: 2,
    17: 2, 19: 2, 20: 4, 21: 2, 22: 3, 23: 2, 24: 3, 25: 5, 26: 3, 27: 2,
}
ACTIVITY_NOISE_TOL = {
    2: 5, 11: 1, 16: 1, 12: 5, 13: 2, 14: 5, 15: 5, 18: 2,  # [PAPER]
    1: 3, 3: 4, 4: 3, 5: 4, 6: 3, 7: 4, 8: 3, 9: 4, 10: 3,
    17: 4, 19: 4, 20: 2, 21: 3, 22: 4, 23: 3, 24: 3, 25: 3, 26: 4, 27: 3,
}
ACTIVITY_CATEGORY = {
    2: "Away", 11: "Rest", 16: "Rest", 12: "Entertainment", 13: "Work",
    14: "Hygiene", 15: "Hygiene", 18: "Entertainment",  # [PAPER]
    1: "Other", 3: "Chores", 4: "Meal", 5: "Chores", 6: "Meal", 7: "Chores",
    8: "Meal", 9: "Chores", 10: "Meal", 17: "Entertainment", 19: "Chores",
    20: "Rest", 21: "Hygiene", 22: "Hygiene", 23: "Meal", 24: "Rest",
    25: "Health", 26: "Health", 27: "Hygiene",
}
CATEGORY_LIST = sorted(set(ACTIVITY_CATEGORY.values()))

# ─────────────────────────────────────────────────────────────────────────
# Conflict severity/type matrix. 11 CONFIRMED pairs (from the paper's own
# conflict-matrix figure); the paper states 16 total pairs exist but only
# gives one representative example per severity/type category, so 5 pairs
# are UNSPECIFIED and absent here. This UNDERCOUNTS conflicts -- documented
# limitation, not a bug.
# ─────────────────────────────────────────────────────────────────────────
CONFLICT_SEVERITY = {
    (11, 12): 3, (11, 16): 3,
    (12, 13): 2, (12, 17): 3, (12, 18): 2,
    (13, 17): 1, (13, 22): 1,
    (14, 15): 3,
    (16, 17): 2, (16, 22): 2,
    (17, 18): 1,
}
CONFLICT_TYPE = {
    (11, 12): "NOISE", (11, 16): "NOISE",
    (12, 13): "DISTRACTION", (12, 17): "NOISE", (12, 18): "DISTRACTION",
    (13, 17): "DISTRACTION", (13, 22): "DISTRACTION",
    (14, 15): "RESOURCE",
    (16, 17): "DISTRACTION", (16, 22): "DISTRACTION",
    (17, 18): "DISTRACTION",
}
# symmetrize
_sym_sev, _sym_type = {}, {}
for (a, b), s in CONFLICT_SEVERITY.items():
    _sym_sev[(a, b)] = s
    _sym_sev[(b, a)] = s
    t = CONFLICT_TYPE[(a, b)]
    _sym_type[(a, b)] = t
    _sym_type[(b, a)] = t
CONFLICT_SEVERITY = _sym_sev
CONFLICT_TYPE = _sym_type

QUIET_ACTIVITIES = {11, 13, 16, 18}  # Sleeping, Studying, Napping, Reading
BATHROOM_ACTIVITIES = {14, 15}       # Having Shower, Toileting


def conflict_severity_vec(a1, a2):
    """Vectorized severity lookup (0 if pair not in the matrix)."""
    out = np.zeros(len(a1), dtype=np.int8)
    pairs = list(zip(a1.tolist(), a2.tolist()))
    lookup = CONFLICT_SEVERITY
    out[:] = [lookup.get(p, 0) for p in pairs]
    return out


# ─────────────────────────────────────────────────────────────────────────
# Rolling one-hour statistics (Group F). O(N) incremental sliding window.
# ─────────────────────────────────────────────────────────────────────────

def rolling_mean_causal(indicator, window=3600):
    """Trailing rolling mean over [t-window, t), causal (excludes t itself
    conceptually via the t-1 shift applied by the caller)."""
    csum = np.concatenate([[0], np.cumsum(indicator, dtype=np.float64)])
    n = len(indicator)
    out = np.zeros(n, dtype=np.float32)
    for t in range(n):
        lo = max(0, t - window)
        cnt = t - lo
        if cnt > 0:
            out[t] = (csum[t] - csum[lo]) / cnt
    return out


def rolling_mean_causal_fast(indicator, window=3600):
    """Vectorized version of the above (much faster than the Python loop)."""
    n = len(indicator)
    csum = np.concatenate([[0.0], np.cumsum(indicator, dtype=np.float64)])
    idx = np.arange(n)
    lo = np.clip(idx - window, 0, None)
    cnt = idx - lo
    cnt_safe = np.where(cnt == 0, 1, cnt)
    out = (csum[idx] - csum[lo]) / cnt_safe
    out[cnt == 0] = 0.0
    return out.astype(np.float32)


def rolling_mode_causal(arr, window=3600):
    """O(N) trailing rolling mode (most frequent value in [t-window, t))."""
    n = len(arr)
    max_code = int(arr.max()) + 1
    counts = [0] * (max_code + 1)
    out = np.zeros(n, dtype=arr.dtype)
    arr_list = arr.tolist()
    for t in range(n):
        # window is [t-window, t) -- i.e. does NOT include current t,
        # so we compute the mode BEFORE adding index t's value
        best_v, best_c = 0, -1
        for c in range(1, max_code + 1):
            if counts[c] > best_c:
                best_c = counts[c]
                best_v = c
        out[t] = best_v
        v = arr_list[t]
        counts[v] += 1
        if t >= window:
            old = arr_list[t - window]
            counts[old] -= 1
    return out


# ─────────────────────────────────────────────────────────────────────────
# Group A: Temporal features (14)
# ─────────────────────────────────────────────────────────────────────────

def build_group_a_temporal(N, day_offset=0):
    t = (np.arange(N) + day_offset * 86400) % 86400
    hour = t / 3600.0
    hour_sin = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    hour_cos = np.cos(2 * np.pi * hour / 24).astype(np.float32)

    tod = np.zeros((N, 4), dtype=np.float32)  # Night, Morning, Afternoon, Evening
    tod[(hour >= 0) & (hour < 6), 0] = 1
    tod[(hour >= 6) & (hour < 12), 1] = 1
    tod[(hour >= 12) & (hour < 18), 2] = 1
    tod[(hour >= 18) & (hour < 24), 3] = 1

    day_idx = (np.arange(N) // 86400 + day_offset) % 7
    dow = np.zeros((N, 7), dtype=np.float32)
    dow[np.arange(N), day_idx] = 1
    weekend = ((day_idx == 5) | (day_idx == 6)).astype(np.float32).reshape(-1, 1)

    names = ["hour_sin", "hour_cos",
             "tod_Night", "tod_Morning", "tod_Afternoon", "tod_Evening"] + \
            [f"dow_{i}" for i in range(7)] + ["is_weekend"]
    X = np.hstack([hour_sin.reshape(-1, 1), hour_cos.reshape(-1, 1),
                   tod, dow, weekend]).astype(np.float32)
    assert X.shape[1] == 14
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Group B: Sensor features (22)
# ─────────────────────────────────────────────────────────────────────────

def build_group_b_sensors(sensors):
    s_sum = sensors.sum(axis=1, keepdims=True)
    s_mean = sensors.mean(axis=1, keepdims=True)
    names = [f"sensor_{i+1}" for i in range(20)] + ["sensor_sum", "sensor_mean"]
    X = np.hstack([sensors, s_sum, s_mean]).astype(np.float32)
    assert X.shape[1] == 22
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Group C: Lag features (10) -- 5 per resident. fill_mode controls day-
# boundary handling: 'backward' matches the ORIGINAL paper's stated
# (leaky) approach; 'forward' matches the fix.
# ─────────────────────────────────────────────────────────────────────────

def build_group_c_lags(r1, r2, k=5, fill_mode="forward"):
    N = len(r1)
    cols, names = [], []
    for res_arr, prefix in [(r1, "R1"), (r2, "R2")]:
        for lag in range(1, k + 1):
            lagged = np.empty(N, dtype=res_arr.dtype)
            lagged[lag:] = res_arr[:-lag]
            if fill_mode == "backward":
                # LEAKY: fill early rows using values from LATER in the
                # sequence (uses future information) -- matches the
                # original paper's stated (flawed) approach
                lagged[:lag] = res_arr[lag] if N > lag else res_arr[0]
            else:
                # forward/causal: repeat the first known value backward
                # (no future information used)
                lagged[:lag] = res_arr[0]
            cols.append(lagged.astype(np.float32).reshape(-1, 1))
            names.append(f"{prefix}_lag_{lag}")
    X = np.hstack(cols)
    assert X.shape[1] == 2 * k
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Group D: Cross-resident features (7). leak_mode controls whether these
# use CURRENT activity (leaky, original) or t-1 (causal, corrected).
# ─────────────────────────────────────────────────────────────────────────

def build_group_d_cross_resident(r1, r2, leak_mode="causal"):
    if leak_mode == "leaky":
        a1, a2 = r1, r2  # ORIGINAL: uses current (target) activity -- leakage
    else:
        a1 = np.concatenate([[r1[0]], r1[:-1]])  # t-1, causal
        a2 = np.concatenate([[r2[0]], r2[:-1]])

    is_sync = (a1 == a2).astype(np.float32)
    cat1 = np.array([ACTIVITY_CATEGORY.get(int(v), "Other") for v in a1])
    cat2 = np.array([ACTIVITY_CATEGORY.get(int(v), "Other") for v in a2])
    same_cat = (cat1 == cat2).astype(np.float32)
    both_home = ((a1 != GOING_OUT_CODE) & (a2 != GOING_OUT_CODE)).astype(np.float32)
    one_away = ((a1 == GOING_OUT_CODE) ^ (a2 == GOING_OUT_CODE)).astype(np.float32)

    prio1 = np.array([ACTIVITY_PRIORITY.get(int(v), 3) for v in a1])
    prio2 = np.array([ACTIVITY_PRIORITY.get(int(v), 3) for v in a2])
    prio_diff = np.abs(prio1 - prio2).astype(np.float32)

    noise1 = np.array([ACTIVITY_NOISE_TOL.get(int(v), 3) for v in a1])
    noise2 = np.array([ACTIVITY_NOISE_TOL.get(int(v), 3) for v in a2])
    noise_diff = np.abs(noise1 - noise2).astype(np.float32)

    pair_encoding = (28 * a1 + a2).astype(np.float32)

    names = ["IsSynchronised", "SameCategory", "BothHome", "OneAway",
             "PriorityDiff", "NoiseDiff", "ActivityPairEncoding"]
    X = np.stack([is_sync, same_cat, both_home, one_away,
                  prio_diff, noise_diff, pair_encoding], axis=1).astype(np.float32)
    assert X.shape[1] == 7
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Group E: Conflict-risk features (3). Same leak_mode toggle as Group D.
# ─────────────────────────────────────────────────────────────────────────

def build_group_e_conflict_risk(r1, r2, leak_mode="causal"):
    if leak_mode == "leaky":
        a1, a2 = r1, r2
    else:
        a1 = np.concatenate([[r1[0]], r1[:-1]])
        a2 = np.concatenate([[r2[0]], r2[:-1]])

    tv_conflict = (((a1 == 12) & np.isin(a2, list(QUIET_ACTIVITIES))) |
                   ((a2 == 12) & np.isin(a1, list(QUIET_ACTIVITIES)))).astype(np.float32)
    severity = conflict_severity_vec(a1, a2).astype(np.float32)
    bathroom_conflict = (np.isin(a1, list(BATHROOM_ACTIVITIES)) &
                         np.isin(a2, list(BATHROOM_ACTIVITIES)) &
                         (a1 != a2)).astype(np.float32)

    names = ["TVConflictRisk", "ConflictSeverity", "BathroomConflictRisk"]
    X = np.stack([tv_conflict, severity, bathroom_conflict], axis=1).astype(np.float32)
    assert X.shape[1] == 3
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Group F: FP-Growth proxy features (4). Always causal (rolling window
# over the PAST hour only) regardless of leak_mode -- these are aggregate
# statistics, not direct copies of the current label, so they don't have
# the same leakage concern as Groups D/E; still computed strictly from
# [t-3600, t) to be safe.
# ─────────────────────────────────────────────────────────────────────────

def build_group_f_fpgrowth_proxy(r1, r2, window=3600):
    a1_lag1 = np.concatenate([[r1[0]], r1[:-1]])
    a2_lag1 = np.concatenate([[r2[0]], r2[:-1]])

    is_sync_lag1 = (a1_lag1 == a2_lag1).astype(np.float32)
    sync_rate_1h = rolling_mean_causal_fast(is_sync_lag1, window=window)

    conflict_lag1 = (conflict_severity_vec(a1_lag1, a2_lag1) > 0).astype(np.float32)
    conflict_rate_1h = rolling_mean_causal_fast(conflict_lag1, window=window)

    r1_most_freq_1h = rolling_mode_causal(r1, window=window).astype(np.float32)
    r2_most_freq_1h = rolling_mode_causal(r2, window=window).astype(np.float32)

    names = ["sync_rate_1h", "conflict_rate_1h", "r1_most_freq_1h", "r2_most_freq_1h"]
    X = np.stack([sync_rate_1h, conflict_rate_1h, r1_most_freq_1h, r2_most_freq_1h],
                axis=1).astype(np.float32)
    assert X.shape[1] == 4
    return X, names


# ─────────────────────────────────────────────────────────────────────────
# Full 60-feature assembly
# ─────────────────────────────────────────────────────────────────────────

def build_features_60(data, leak_mode="causal", fill_mode="forward",
                      day_offset=0, lag_k=5, verbose=False):
    """
    data: (N, 22) raw array -- cols 0-19 sensors, 20=R1 activity, 21=R2 activity
    leak_mode: 'leaky' (matches original submission, Groups D/E at current t)
               or 'causal' (matches the fix, Groups D/E at t-1)
    fill_mode: 'backward' (matches original stated approach, leaky) or
               'forward' (matches the fix)
    day_offset: which day this data block starts at, for correct hour/DOW
               computation when processing a slice rather than from day 0
    lag_k: number of individual per-second lag features PER RESIDENT in
           Group C (paper default = 5, giving 10 total lag columns and
           60 total features). For the lag-sensitivity sweep (paper
           Table 10), this scales total feature count as 50 + 2*lag_k
           -- e.g. lag_k=300 gives 650 total features, matching the
           paper's reported counts exactly (52, 60, 110, 170, 650 for
           k=1,5,30,60,300).

    Returns: X (N, 50+2*lag_k) float32, r1, r2 (int arrays), feature_names (list[str])
    """
    N = len(data)
    sensors = data[:, :20].astype(np.float32)
    r1 = data[:, 20].copy()
    r2 = data[:, 21].copy()

    Xa, na = build_group_a_temporal(N, day_offset=day_offset)
    Xb, nb = build_group_b_sensors(sensors)
    Xc, nc = build_group_c_lags(r1, r2, k=lag_k, fill_mode=fill_mode)
    Xd, nd = build_group_d_cross_resident(r1, r2, leak_mode=leak_mode)
    Xe, ne = build_group_e_conflict_risk(r1, r2, leak_mode=leak_mode)
    Xf, nf = build_group_f_fpgrowth_proxy(r1, r2)

    if verbose:
        for label, X in [("A-temporal", Xa), ("B-sensor", Xb), ("C-lag", Xc),
                         ("D-cross-res", Xd), ("E-conflict-risk", Xe),
                         ("F-fpgrowth", Xf)]:
            print(f"  Group {label}: {X.shape}")

    X = np.hstack([Xa, Xb, Xc, Xd, Xe, Xf]).astype(np.float32)
    names = na + nb + nc + nd + ne + nf
    expected = 50 + 2 * lag_k
    assert X.shape[1] == expected, f"Expected {expected} features, got {X.shape[1]}"
    assert len(names) == expected
    return X, r1, r2, names


# ─────────────────────────────────────────────────────────────────────────
# Exact model hyperparameters (Section 3.4)
# ─────────────────────────────────────────────────────────────────────────

def get_paper_models(use_gpu=False):
    """Model instances matching the paper's EXACT documented hyperparameters.

    use_gpu=True requests GPU acceleration for XGBoost and LightGBM (the
    only two of the four models that support it). GLM (sklearn
    LogisticRegression) and RandomForest (sklearn RandomForestClassifier)
    are CPU-only regardless of this flag -- scikit-learn has no GPU
    backend for these; only a separate library (NVIDIA's cuML) would
    change that, which is a bigger swap than a parameter flag.

    On Kaggle, GPU must ALSO be enabled at the platform level:
    Notebook Settings -> Accelerator -> GPU. This flag alone does nothing
    if that setting is off.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    models = {}

    glm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4,
            class_weight="balanced", n_jobs=-1, random_state=42)),
    ])
    models["GLM"] = glm

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced",
        n_jobs=-1, random_state=42)

    try:
        import xgboost as xgb
        xgb_kwargs = dict(
            n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8,
            eval_metric="mlogloss", n_jobs=-1, random_state=42, verbosity=0)
        if use_gpu:
            xgb_kwargs["tree_method"] = "hist"
            xgb_kwargs["device"] = "cuda"
        models["XGBoost"] = xgb.XGBClassifier(**xgb_kwargs)
    except ImportError:
        pass

    try:
        import lightgbm as lgb
        # RESOLVED CONFIG (see step22_lightgbm_stability_search.py /
        # step25_verify_slow_lr_all_splits.py): the original config below
        # (n_estimators=300, learning_rate=0.05) is UNSTABLE for House
        # A/Resident 1 under the corrected causal features (1/7 seeds
        # converge). learning_rate=0.02 + n_estimators=750 resolves this
        # completely (std 0.22% across seeds vs 32.58% originally) and was
        # verified safe to apply uniformly across all four splits (max
        # cost elsewhere: -0.29pp). This is now the single source of truth
        # for LightGBM's configuration -- every script that calls
        # get_paper_models() gets this resolved config automatically,
        # rather than each script needing to remember to override it
        # separately (which caused real contamination bugs in step23 and
        # step28 before this fix).
        lgb_kwargs = dict(
            n_estimators=750, max_depth=15, num_leaves=127, learning_rate=0.02,
            class_weight="balanced", min_child_samples=5,
            n_jobs=-1, random_state=42, verbose=-1)
        if use_gpu:
            lgb_kwargs["device"] = "gpu"
        models["LightGBM"] = lgb.LGBMClassifier(**lgb_kwargs)
    except ImportError:
        pass

    return models


if __name__ == "__main__":
    print("Running paper_features.py self-test with synthetic data...")
    rng = np.random.default_rng(0)
    N = 20000
    fake = np.zeros((N, 22), dtype=int)
    ep_len = 300
    n_ep = N // ep_len + 1
    r1v = rng.integers(1, 20, size=n_ep)
    r2v = rng.integers(1, 20, size=n_ep)
    fake[:, 20] = np.repeat(r1v, ep_len)[:N]
    fake[:, 21] = np.repeat(r2v, ep_len)[:N]
    fake[:, :20] = rng.integers(0, 2, size=(N, 20))

    for leak_mode in ["leaky", "causal"]:
        for fill_mode in ["backward", "forward"]:
            X, r1, r2, names = build_features_60(
                fake, leak_mode=leak_mode, fill_mode=fill_mode, verbose=False)
            n_nan = np.isnan(X).sum()
            print(f"  [{leak_mode}/{fill_mode}] X shape={X.shape}, "
                  f"{len(names)} names, NaNs={n_nan}")
            assert X.shape == (N, 60)
            assert len(names) == 60
            assert n_nan == 0

    print("\nGroup breakdown:")
    build_features_60(fake, verbose=True)

    print("\nTesting get_paper_models()...")
    models = get_paper_models()
    print(f"  Available models: {list(models.keys())}")

    print("\nSelf-test PASSED.")
