#!/usr/bin/env python3
"""
common.py — Shared utilities for the ARAS verification project.

This is the SINGLE SOURCE OF TRUTH for:
  - data loading
  - feature engineering (two modes: 'persecond' and 'episode')
  - safe label encoding (fixes the XGBoost/LightGBM contiguous-label bug)
  - model factory

Every step script imports from here. Fixing a bug here fixes it everywhere,
instead of hunting through multiple copy-pasted blocks.
"""

import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


# ─────────────────────────────────────────────────────────────────────────
# ARAS activity labels (official, 1-indexed, from Alemdar et al. 2013)
# ─────────────────────────────────────────────────────────────────────────
ACTIVITY_NAMES = {
    1: "Other", 2: "Going Out", 3: "Preparing Breakfast", 4: "Having Breakfast",
    5: "Preparing Lunch", 6: "Having Lunch", 7: "Preparing Dinner",
    8: "Having Dinner", 9: "Washing Dishes", 10: "Having Snack", 11: "Sleeping",
    12: "Watching TV", 13: "Studying", 14: "Having Shower", 15: "Toileting",
    16: "Napping", 17: "Using Internet", 18: "Reading Book", 19: "Laundry",
    20: "Shaving", 21: "Brushing Teeth", 22: "Talking on the Phone",
    23: "Listening to Music", 24: "Cleaning", 25: "Having Conversation",
    26: "Having Guest", 27: "Changing Clothes",  # corrected to match the ARAS README
}
GOING_OUT_CODE = 2  # used for BothHome/OneAway features


# ─────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────

def load_house(directory, max_days=None, verbose=True):
    """
    Load all DAY_*.txt files from a directory into one (N, 22) int array.
    Columns 0-19 = sensors S1-S20, column 20 = R1 activity, column 21 = R2 activity.

    Returns: data (N,22) int array, n_days (int)
    """
    import re
    p = Path(directory)
    files = list(p.glob("DAY_*.txt")) or list(p.glob("day_*.txt")) or list(p.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No DAY_*.txt files found in {directory}")
    # Sort by the NUMBER in the file name. A plain sorted()
    # is lexicographic (DAY_1, DAY_10, ..., DAY_19, DAY_2, ...) and silently
    # scrambles the chronology when names are not zero-padded.
    def _day_number(f):
        m = re.findall(r"\d+", f.stem)
        return int(m[-1]) if m else 10**9
    files = sorted(files, key=_day_number)
    nums = [_day_number(f) for f in files]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        raise ValueError(f"Day files are not consecutive in {directory}: {nums}")
    if verbose:
        print(f"  Day order: {nums[0]}..{nums[-1]} ({len(nums)} files, chronological)")
    if max_days is not None:
        files = files[:max_days]

    days = []
    for f in files:
        d = np.loadtxt(f, dtype=int)
        if d.ndim != 2 or d.shape[1] != 22:
            if verbose:
                print(f"  WARNING: {f.name} has shape {d.shape}, expected (*, 22) — skipping")
            continue
        days.append(d)

    if not days:
        raise ValueError(f"No valid day files loaded from {directory}")

    data = np.vstack(days)
    if verbose:
        print(f"  Loaded {len(days)} day(s) from {directory} -> {data.shape[0]:,} rows")
    return data, len(days)


def temporal_split(data, test_days=8):
    """Last `test_days` days = test, everything before = train."""
    n_test = test_days * 86400
    if n_test >= len(data):
        raise ValueError(
            f"test_days={test_days} ({n_test} rows) >= total rows ({len(data)})"
        )
    return data[:-n_test], data[-n_test:]


# ─────────────────────────────────────────────────────────────────────────
# EPISODE UTILITIES
# ─────────────────────────────────────────────────────────────────────────

def get_episode_ids(activity_seq):
    """0-based episode index per timestep; increments whenever activity changes."""
    changes = np.concatenate([[True], activity_seq[1:] != activity_seq[:-1]])
    return np.cumsum(changes) - 1


def get_episode_labels(activity_seq, episode_ids):
    """Array mapping episode_id -> activity label (label of first row in episode)."""
    n_episodes = episode_ids[-1] + 1
    first_idx = np.searchsorted(episode_ids, np.arange(n_episodes))
    return activity_seq[first_idx]


def denoise_episodes(activity_seq, min_duration):
    """
    Merge episodes shorter than `min_duration` seconds into the PRECEDING
    episode. This models a possible 'debounce window' interpretation of the
    paper's Fig.4 x-axis (Lag Window Size k seconds): if k is a minimum-dwell
    threshold for episode segmentation rather than a raw per-second lag
    offset, small values of k (1-300s) barely change segmentation, since most
    real activities last minutes -- which would explain the FLAT accuracy
    curve seen in the paper (as opposed to the degrading curve we get with
    literal per-second lag offsets).

    This is a single-pass approximation: chains of several very short
    episodes in a row may not be fully merged. Good enough for a sensitivity
    sweep; not claimed to be the literal original implementation.
    """
    if min_duration <= 1:
        return activity_seq.copy()
    ep_ids = get_episode_ids(activity_seq)
    n_ep = ep_ids[-1] + 1
    counts = np.bincount(ep_ids, minlength=n_ep)
    ep_labels = get_episode_labels(activity_seq, ep_ids)
    new_labels = ep_labels.copy()
    for e in range(1, n_ep):
        if counts[e] < min_duration:
            new_labels[e] = new_labels[e - 1]
    return new_labels[ep_ids]


# ─────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────

def _shift1(arr):
    """Causal 1-step shift: value at t becomes value at t-1 (first row repeats)."""
    return np.concatenate([arr[0:1], arr[:-1]], axis=0)


def build_features(data, mode="episode", lag_param=5, n_lag=5):
    """
    Build the feature matrix for BOTH residents from raw (N,22) data.

    mode="persecond":
        R{1,2}_lag_1 .. R{1,2}_lag_{lag_param} = raw activity value at
        t-1, t-2, ..., t-lag_param seconds (literal offsets).

    mode="episode":
        First denoise each resident's activity sequence with a debounce
        window of `lag_param` seconds (merging short blips into the
        preceding episode). Then R{1,2}_lag_1 .. R{1,2}_lag_{n_lag} =
        the activity label of the 1st, 2nd, ..., n_lag-th PREVIOUS EPISODE
        (not raw seconds-ago offsets).

    All other features (sensors, hour_sin/cos, cross-resident context) are
    identical between modes and always use a strict t-1 causal shift.

    Returns: X (float32, N x F), r1 (int, N), r2 (int, N), feature_names (list[str])
    """
    N = len(data)
    sensors = data[:, :20].astype(np.float32)
    r1 = data[:, 20].copy()
    r2 = data[:, 21].copy()

    feat_cols = []
    names = []

    # --- sensors (causal t-1) ---
    s_lag = _shift1(sensors)
    feat_cols.append(s_lag)
    names += [f"sensor_{i+1}" for i in range(20)]
    feat_cols.append(s_lag.sum(axis=1, keepdims=True)); names.append("sensor_sum")
    feat_cols.append(s_lag.mean(axis=1, keepdims=True)); names.append("sensor_mean")

    # --- time of day ---
    t = np.arange(N) % 86400
    hour_sin = np.sin(2 * np.pi * t / 86400).astype(np.float32).reshape(-1, 1)
    hour_cos = np.cos(2 * np.pi * t / 86400).astype(np.float32).reshape(-1, 1)
    feat_cols += [hour_sin, hour_cos]
    names += ["hour_sin", "hour_cos"]

    # --- activity lag features ---
    if mode == "persecond":
        k = lag_param
        for res_arr, prefix in [(r1, "R1"), (r2, "R2")]:
            for lag in range(1, k + 1):
                lagged = np.concatenate(
                    [np.full(lag, res_arr[0]), res_arr[:-lag]]
                ).astype(np.float32)
                feat_cols.append(lagged.reshape(-1, 1))
                names.append(f"{prefix}_lag_{lag}")
    elif mode == "episode":
        debounce_k = lag_param
        for res_arr, prefix in [(r1, "R1"), (r2, "R2")]:
            denoised = denoise_episodes(res_arr, min_duration=debounce_k)
            ep_ids = get_episode_ids(denoised)
            ep_labels = get_episode_labels(denoised, ep_ids)
            for lag in range(1, n_lag + 1):
                lookup = np.clip(ep_ids - lag, 0, None)
                lagged_labels = ep_labels[lookup].astype(np.float32)
                feat_cols.append(lagged_labels.reshape(-1, 1))
                names.append(f"{prefix}_lag_{lag}")
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'persecond' or 'episode')")

    # --- cross-resident context (causal t-1) ---
    r1_lag1 = _shift1(r1.reshape(-1, 1)).flatten()
    r2_lag1 = _shift1(r2.reshape(-1, 1)).flatten()
    both_home = ((r1_lag1 != GOING_OUT_CODE) & (r2_lag1 != GOING_OUT_CODE)).astype(np.float32).reshape(-1, 1)
    one_away = ((r1_lag1 == GOING_OUT_CODE) ^ (r2_lag1 == GOING_OUT_CODE)).astype(np.float32).reshape(-1, 1)
    synced = (r1_lag1 == r2_lag1).astype(np.float32).reshape(-1, 1)
    feat_cols += [both_home, one_away, synced]
    names += ["BothHome_t-1", "OneAway_t-1", "IsSynchronised_t-1"]

    X = np.hstack(feat_cols).astype(np.float32)
    assert X.shape == (N, len(names)), f"Shape mismatch: X={X.shape}, names={len(names)}"
    return X, r1, r2, names


# ─────────────────────────────────────────────────────────────────────────
# SAFE LABEL ENCODING  (fixes the XGBoost/LightGBM contiguous-label bug)
# ─────────────────────────────────────────────────────────────────────────
#
# ROOT CAUSE of earlier crashes: fitting LabelEncoder on the UNION of
# train+test labels, then transforming only y_train, can produce
# NON-CONTIGUOUS integers whenever y_train doesn't contain every class in
# the union (e.g. resident R2 has 19 classes but R1 has a different 19).
# XGBoost/LightGBM require strictly contiguous 0..K-1 labels.
#
# FIX: fit the encoder on y_train ONLY (guaranteed contiguous by
# construction), then for y_test, filter out any rows whose class never
# appeared in training (a model literally cannot predict a class it never
# saw). Those filtered-out rows count as incorrect when computing accuracy
# (this is the same convention argmax classifiers implicitly follow).
# ─────────────────────────────────────────────────────────────────────────

def safe_encode_fit(y_train):
    enc = LabelEncoder()
    enc.fit(np.unique(y_train))
    return enc


def safe_encode_test(enc, y_test):
    """Returns (known_mask, yv_enc) where yv_enc only covers known-class rows."""
    known_mask = np.isin(y_test, enc.classes_)
    yv_enc = enc.transform(y_test[known_mask]).astype(np.int32)
    return known_mask, yv_enc


# ─────────────────────────────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────────────────────────────

def get_models():
    """Fresh model instances. Call this every time you need models —
    never reuse a fitted instance across a different resident/split,
    since XGBoost/LightGBM can retain internal state."""
    models = {
        "GLM": LogisticRegression(
            max_iter=1000, C=1.0, solver="saga", tol=1e-4,
            n_jobs=-1, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", n_jobs=-1, random_state=42, verbosity=0)
    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=63, max_depth=6, learning_rate=0.1,
            n_jobs=-1, random_state=42, verbose=-1)
    return models


def train_eval(model_template, X_train, y_train, X_test, y_test):
    """
    Train one model and evaluate it, using the safe-encoding pattern above.
    `model_template` is used only to read hyperparameters via get_params();
    a genuinely fresh instance is created internally so no state leaks
    between calls (critical for XGBoost/LightGBM correctness).

    Returns dict with: acc, macro_f1, per_class_f1 (dict: label->f1),
    train_time, n_classes_train, n_unknown_test
    """
    enc = safe_encode_fit(y_train)
    n_classes = len(enc.classes_)
    yt_enc = enc.transform(y_train).astype(np.int32)
    known_mask, yv_enc = safe_encode_test(enc, y_test)

    params = model_template.get_params()
    if HAS_LGB and isinstance(model_template, lgb.LGBMClassifier):
        params["objective"] = "multiclass"
        params["num_class"] = n_classes
    fresh_model = model_template.__class__(**params)

    t0 = time.time()
    fresh_model.fit(X_train, yt_enc)
    train_time = time.time() - t0

    pred_full = fresh_model.predict(X_test)
    pred_full = np.clip(np.round(np.asarray(pred_full)).astype(np.int32), 0, n_classes - 1)
    pred_known = pred_full[known_mask]

    correct = int(np.sum(pred_known == yv_enc))
    acc = correct / len(y_test) * 100

    if len(yv_enc) > 0:
        macro_f1 = f1_score(yv_enc, pred_known, average="macro",
                             labels=np.unique(yv_enc), zero_division=0)
        per_class_scores = f1_score(yv_enc, pred_known, average=None,
                                     labels=np.unique(yv_enc), zero_division=0)
        per_class_f1 = {
            int(enc.inverse_transform([c])[0]): float(s)
            for c, s in zip(np.unique(yv_enc), per_class_scores)
        }
    else:
        macro_f1 = 0.0
        per_class_f1 = {}

    return {
        "acc": acc,
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_f1,
        "train_time": train_time,
        "n_classes_train": n_classes,
        "n_unknown_test": int((~known_mask).sum()),
    }


# ─────────────────────────────────────────────────────────────────────────
# SELF-TEST  (run `python common.py` to sanity-check this module in isolation)
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running common.py self-test with synthetic data...")
    rng = np.random.default_rng(0)
    N = 8000
    fake = np.zeros((N, 22), dtype=int)

    # Simulate episodes with REAL signal: activity persists for ~200s blocks,
    # and sensor 0 is deterministically tied to the activity (so a classifier
    # has something real to learn -- this is a meaningful smoke test, not an
    # adversarial one).
    ep_len = 200
    n_episodes = N // ep_len + 1
    r1_vals = rng.integers(1, 8, size=n_episodes)  # small class count, easy to learn
    r1_full = np.repeat(r1_vals, ep_len)[:N]
    fake[:, 20] = r1_full
    fake[:, 21] = rng.integers(1, 8, size=N)  # R2 uncorrelated dummy

    # sensor_1 mirrors whether activity is even/odd (deterministic, learnable signal)
    fake[:, 0] = (r1_full % 2)
    fake[:, 1:20] = rng.integers(0, 2, size=(N, 19))  # noise sensors

    for mode in ["persecond", "episode"]:
        X, r1, r2, names = build_features(fake, mode=mode, lag_param=5, n_lag=5)
        assert X.shape[0] == N
        assert len(names) == X.shape[1]
        assert not np.isnan(X).any()
        print(f"  [{mode}] X shape={X.shape}, {len(names)} features - OK")

    train, test = fake[:6400], fake[6400:]
    Xtr, r1tr, r2tr, _ = build_features(train, mode="episode")
    Xte, r1te, r2te, _ = build_features(test, mode="episode")
    models = get_models()
    print(f"  Models available: {list(models.keys())}")
    print("  (sensor_1 deterministically encodes activity parity, so models")
    print("   should score well above chance if the pipeline is wired correctly)")
    for name, m in models.items():
        result = train_eval(m, Xtr, r1tr, Xte, r1te)
        print(f"  [{name}] acc={result['acc']:.1f}% macro_f1={result['macro_f1']:.3f} "
              f"unknown_test_rows={result['n_unknown_test']}")
        assert result["acc"] > 15, (
            f"{name} scored only {result['acc']:.1f}% on data with strong "
            "injected signal -- something in the pipeline is likely broken."
        )

    print("\nSelf-test PASSED.")
