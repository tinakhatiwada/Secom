# SECOM Predictive Maintenance — Reproducible Benchmark

A leakage-controlled, uncertainty-aware benchmark of classifiers and
imbalance-handling strategies for rare-failure detection on the UCI **SECOM**
dataset (1,567 samples, **590** sensor features, 104 failures = 6.64% minority
class, 41,951 missing values).

This README documents how to reproduce the paper's results and records the
honest, re-run findings. It supports the manuscript *"Robust Predictive
Maintenance on the SECOM Dataset: A Leakage-Controlled, Uncertainty-Aware
Benchmark under Extreme Class Imbalance"* (Regmi, Khatiwada, Shakya).

> **License / usage:** This repository is released under an **All Rights
> Reserved** proprietary license (see `LICENSE`). The code and results are made
> available for peer review and reproducibility only. No copying, reuse,
> redistribution, or derivative work is permitted without the written
> permission of the authors.

## 1. Data

SECOM is not stored in this repo (see `.gitignore`). Download it and place both
files in a `secom/` directory:

- `secom/secom.data`         — 1,567 × 590 space-separated sensor values
- `secom/secom_labels.data`  — label (−1 pass / 1 fail) + timestamp per row

UCI: https://archive.ics.uci.edu/dataset/179/secom

## 2. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Versions are **pinned** (`requirements.txt`). This matters: scikit-learn
changed its calibration API (`cv="prefit"` was removed in ≥ 1.6), which silently
disabled calibration in an earlier version of the code. If you change the stack,
re-pin and regenerate every reported number so the paper and code stay in sync.

The benchmark trains **15 classifiers** (12 standard models plus XGBoost,
LightGBM and CatBoost when their libraries are installed). XGBoost and LightGBM
are pinned in `requirements.txt`; CatBoost must also be installed to reproduce
the full 15-classifier grid.

## 3. Run

```bash
python main.py            # full pipeline, writes to output/
```

Set `run_multiseed = True` in `main.py` to produce the ten-seed mean ± std
table over seeds **42 and 1–9**. This is the primary basis for all performance
claims and must be run; single-split point metrics are reported only as
best-case values.

## 4. Scope of the benchmark

**15 classifiers × 8 imbalance-handling strategies = 120 configurations.**

- Classifiers: Baseline LR, Baseline Decision Tree, Balanced Random Forest,
  Balanced Bagging, Extra Trees, Gradient Boosting, AdaBoost, SVM (RBF),
  Neural Network, Logistic Regression (elastic-net), K-Neighbors, Gaussian NB,
  XGBoost, LightGBM, CatBoost.
- Strategies: cost-sensitive (no resampling), SMOTE, Borderline-SMOTE,
  SVM-SMOTE, ADASYN, SMOTE+Tomek, SMOTE+ENN, Random Undersampling.

## 5. Reproducible results (ten seeds, audit re-run)

Performance is **unstable on this extreme-imbalance task**; single-split point
metrics overstate achievable performance. Leading configurations
(mean ± std over seeds 42 and 1–9):

| Model + sampler | F1 | ROC-AUC | Threshold |
|---|---|---|---|
| Balanced Bagging + cost-sensitive   | 0.229 ± 0.067 | 0.712 | 0.088 ± 0.039 |
| Gradient Boosting + SVM-SMOTE       | 0.220 ± 0.071 | 0.689 | 0.096 ± 0.044 |
| Balanced Bagging + SMOTE            | 0.203 ± 0.074 | 0.692 | 0.117 ± 0.114 |
| Gradient Boosting + Borderline-SMOTE| 0.203 ± 0.062 | 0.692 | 0.095 ± 0.049 |
| Balanced Bagging + Borderline-SMOTE | 0.195 ± 0.063 | 0.647 | 0.076 ± 0.025 |
| Extra Trees + SMOTE                 | 0.195 ± 0.055 | 0.702 | 0.108 ± 0.054 |

On the single main split, Balanced Bagging + SMOTE reached F1 = 0.340,
MCC = 0.353, ROC-AUC = 0.814 — a **best-case** split, not the expected value
(the ten-seed mean for that configuration is 0.203 ± 0.074).

### Key findings

- **No configuration is statistically dominant.** Across ten seeds the paired
  tests between leading configurations are not significant (e.g. Balanced
  Bagging + SMOTE vs. cost-sensitive: ΔF1 = −0.026, bootstrap 95% CI
  [−0.081, +0.020], Wilcoxon p = 0.846). Of 15 pairwise single-split McNemar
  comparisons, 9 are significant at raw p < 0.05 and 5 survive Bonferroni
  correction. Absence of a significant difference does **not** establish
  equivalence.
- **Comparable cross-validation.** A nested cross-validation that refits the
  whole pipeline (feature selection, resampling, calibration, threshold
  selection) inside each fold gives **F1 = 0.175 ± 0.077**, consistent with the
  ten-seed test mean (0.203). The earlier CV-F1 of 0.149 was taken at the
  default 0.50 cutoff with feature selection fitted outside the folds, and is
  not directly comparable.
- **Calibration** (isotonic, corrected API): Brier 0.076 → 0.057, ECE
  0.099 → 0.041; mean predicted probability 0.165 → 0.067 ≈ true failure rate
  0.067. Calibration improves probability reliability, not discrimination.
  See `output/reliability.png`.
- **Threshold instability.** The F1-optimal threshold is low and seed-dependent
  (e.g. Balanced Bagging + SMOTE: 0.117 ± 0.114); four of ten seeds reach the
  0.05 search-grid floor. Extending the grid below 0.05 shifts those thresholds
  slightly but does not change validation or test F1.
- **Distribution check:** three features differ at raw p < 0.05 (KS test),
  **none** after Bonferroni correction (α = 0.00025). This is a train-vs-test
  check, not confirmed concept drift.
- **Temporal (chronological) split:** discrimination collapses to chance —
  ROC-AUC ≈ 0.42 on a single forward split (F1 = 0.087 vs. 0.103 for flagging
  every unit; 17 failures in a 313-sample test block), and ≈ 0.51 averaged over
  an expanding-window evaluation. Random-split results do **not** transfer to
  realistic forward-in-time deployment; this plausibly reflects distribution
  shift between early and late production. Production use would require
  retraining and drift monitoring.

## 6. Fixes applied (vs. the original code)

| File | Fix | Why |
|---|---|---|
| `models/calibration.py` | Use `FrozenEstimator` for isotonic calibration; warn instead of silently returning an uncalibrated model | `cv="prefit"` removed in sklearn ≥ 1.6 silently disabled calibration |
| `models/tuning.py` | Resampler nested **inside** the GridSearchCV pipeline | Original resampled before CV, leaking SMOTE points across folds (CV scores inflated toward 1.0) |
| `models/registry.py` | Removed AdaBoost `algorithm="SAMME"` kwarg | Removed in sklearn ≥ 1.6 (raised `TypeError`) |
| `run_all.py` | Ten-seed runner (seeds 42, 1–9) with paired significance tests and bootstrap CIs | Primary basis for performance claims |
| `expanding_window.py`, chronological eval | Time-ordered evaluation | Tests forward-in-time generalisation, not just random splits |

## 7. Reproducibility notes

- All preprocessing, resampling, calibration and threshold selection are fit on
  training/calibration data only; the test set is untouched.
- Threshold selection uses a held-out **calibration-validation** slice that is
  disjoint from the data used to fit the isotonic calibrator.
- Fixed `random_state` (default 42); the multi-seed runner uses seeds 42 and
  1–9, matching the manuscript.
- Report the ten-seed results and the nested cross-validation as the headline
  performance; the single-split F1 = 0.340 is a best-case value and is labelled
  as such.
