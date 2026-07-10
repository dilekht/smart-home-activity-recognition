# Multi-Resident Smart Home Activity Recognition: Evaluation Methodology

Source code and experimental results for an independently-verified
evaluation of machine learning methods on multi-resident smart home
activity recognition, using the ARAS dataset.

This repository documents a complete evaluation of four machine learning
methods (GLM, XGBoost, LightGBM, Random Forest) for multi-resident
activity prediction, combined with FP-Growth pattern mining and a
deterministic conflict detection and resolution framework, with a
particular focus on whether standard per-second evaluation protocols in
this domain actually measure what they claim to.

## Important: read this before interpreting the accuracy numbers

Per-second accuracy at 1 Hz sampling in this domain is dominated by
activity persistence (most human activities last minutes, so "predict
the same as last second" is correct >99.9% of the time by construction).
We built a dedicated evaluation restricted to genuine activity
**transitions** (`step27_transition_benchmark.py`) to test whether any of
the four models learn real transition dynamics beyond this trivial
baseline, using a first-order Markov chain (predict the historically most
common *next* activity given the current one) as the fair comparison
point.

**Result: none of the four models beat the Markov baseline at top-1
transition prediction**, in 15 of 16 model/split combinations
(statistically significant via day-block bootstrap in every case but
one). Top-1 accuracy at true transitions averages 7.8–10.0% across all
four models, versus 31.25% for the simple frequency-table baseline. See
`verification/results/transition_benchmark.json` for the full per-split
results, confidence intervals, and top-3 figures.

One partial mitigation: at top-3, the three tree-ensemble methods (48–54%
average) clear the Markov baseline's top-1 (31.25%) by a wide margin,
while GLM does not (29.6%) — suggesting the ensembles retain genuine
transition-relevant signal that a linear model does not, even though none
of the four models reliably rank the correct answer first. We report
this without a confirmed mechanistic explanation.

We are documenting this prominently, in the file a reader is most likely
to check first, rather than only deep in a results file.

## Repository structure

```
.
├── README.md                    (this file)
├── LICENSE                      (MIT for code; see note on the dataset)
├── requirements.txt
├── data/
│   └── README.md                (ARAS dataset is not redistributed; see instructions)
└── verification/
    ├── common.py                 core data loading (ARAS parsing, activity names)
    ├── paper_features.py         the exact 60-feature pipeline (causal + leaky modes)
    ├── paper_eval_common.py       shared model training/evaluation helpers
    ├── step0-step9*.py            initial pipeline construction and diagnostics
    ├── step10_final_summary.py    leaky-vs-corrected accuracy reproduction summary
    ├── step11-step14*.py          ablation, lag sensitivity, temporal CV, per-class F1
    ├── step20_glm_coefficients.py GLM coefficient extraction (interpretability evidence)
    ├── step21_macro_f1_all_splits.py   macro-F1/precision/recall, all 16 cells
    ├── step22_lightgbm_stability_search.py   LightGBM instability diagnosis + fix search
    ├── step23_cross_model_statistical_tests.py   pairwise + Friedman/Nemenyi (initial)
    ├── step24_confusion_matrix_rare_classes.py   confusion matrix for F1=0 classes
    ├── step25_verify_slow_lr_all_splits.py       verifies the LightGBM fix generalizes
    ├── step26_inference_latency.py               per-model prediction latency
    ├── step27_transition_benchmark.py            the transition-level benchmark
    ├── step28_macro_f1_statistical_tests.py      cross-model statistical tests on macro-F1
    ├── verify_class_imbalance_claim.py            independent check of a class-imbalance claim
    ├── diagnose_lgbm_*.py                         early LightGBM instability diagnostics
    ├── regenerate_*.py                            figure regeneration from results/
    └── results/                                   JSON output from every script above
```

Note: `paper_features.py` keeps its filename from earlier in development;
it contains the feature-engineering and model-configuration pipeline used
by every script in this repository, not anything specific to an external
document.

## Reproducing the results

1. Obtain the ARAS dataset (see `data/README.md`) and place it as
   `data/HouseA/` and `data/HouseB/` alongside this repository.
2. `pip install -r requirements.txt`
3. From inside `verification/`, run scripts with paths relative to the
   sibling `data/` directory, e.g.:
   ```bash
   cd verification
   python step9_paper_reproduction.py --house_a ../data/HouseA --house_b ../data/HouseB --tag corrected --out_dir results
   python step27_transition_benchmark.py --house_a ../data/HouseA --house_b ../data/HouseB --out_dir results
   ```
4. Each script prints its results to console and saves a JSON file to
   `results/`. The JSON files already in this repository were produced by
   exactly these commands on an Intel i7-12700H, 16GB RAM, Windows 11
   machine; re-running should reproduce them closely, modulo
   model-training randomness where noted (e.g. the documented LightGBM
   seed sensitivity — see `step22_lightgbm_stability_search.py`).

## Key methodological findings

- **Target leakage identified and corrected**: an earlier version of the
  cross-resident and conflict-risk features used current-timestep
  activity labels, a near-bijective encoding of the prediction target
  itself. Fixed to use only $t-1$ information; quantified effect of the
  fix is $-1.05$ to $+0.89$ percentage points per model (modest, since
  persistence dominates regardless).
- **Invalid significance testing corrected**: replaced a per-second
  paired t-test (badly overconfident given >99.9% autocorrelation) with a
  day-block bootstrap throughout.
- **LightGBM training instability diagnosed and resolved**: the
  originally-documented configuration is unstable for one of four splits
  under the corrected features (1 of 7 seeds converge). A systematic
  search found `learning_rate=0.02, n_estimators=750` (vs. the original
  0.05/300) resolves this with negligible cost elsewhere (`step22`,
  `step25`).
- **The transition-benchmark finding described above** (`step27`), the
  most consequential single result in this verification effort.

## License

Code in `verification/` is released under the MIT License (see
`LICENSE`). The ARAS dataset is not included in this repository and is
subject to its own license from the original authors (Alemdar et al.).
