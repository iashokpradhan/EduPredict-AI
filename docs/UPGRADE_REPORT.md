# EduPredict AI v2.0: Upgrade Report

Companion to the capstone report. All numbers below are produced by `python -m src.build_synthetic_demo_models` (seed 42) and live in `models/evaluation_report.json`. **They come from synthetic data**; re-run `python -m src.build_models` with the authorised dataset to get real-data figures before quoting them.

## 1. Problems found in v1 (audit)

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | Diagnostics, "UCI benchmark" and calibration endpoints returned **hard-coded numbers**, not computed ones | Critical (academic integrity) | `src/training.py` computes everything; `ml_benchmark.py` deleted |
| 2 | Deployed models trained on synthetic data while UI showed real-dataset figures | Critical | Provenance badge, model card, `data_source` in every response |
| 3 | Google login accepted **any** token for any `@iilm.edu` email (account takeover incl. advisor) | Critical | Server-side verification with Google; verified email used |
| 4 | Anyone could self-register with `role="advisor"` | Critical | Role from server allow-list only |
| 5 | Hard-coded default JWT secret in source | High | Env secret or random per-process key |
| 6 | Batch screening, alert e-mail, audit history had **no authentication** (open mail relay) | High | Advisor-only; recipient domain restricted |
| 7 | Stored XSS path: recipient e-mail unescaped in preview HTML, rendered via `innerHTML` | High | Escaped; `DOMParser` rendering |
| 8 | Malformed token signature caused HTTP 500 | Medium | Returns 401 |
| 9 | Fixed ±0.21 "interval" regardless of input | Medium | Split-conformal interval |
| 10 | Attribution did not sum to prediction; baseline hard-coded | Medium | Exact Shapley values |
| 11 | Power BI slicers, impact bars, percentile messages were client-side constants | Medium | Live SQL endpoints |
| 12 | CORS `*` with credentials; PBKDF2 100k; no login throttling | Medium | Fixed |
| 13 | CI failed on a clean runner (integration tests raised errors) | Low | Tests skip when private data is absent |

## 2. New capabilities

- **Evaluation pipeline** (`src/training.py`): 60/20/20 split, CV model selection on train only, baselines, bootstrap CI on MAE.
- **Conformal prediction intervals**: finite-sample corrected; held-out coverage 94.2% vs 95% target.
- **Calibrated risk probabilities**: Brier 0.0242 → 0.0061, ECE 0.0355 → 0.0052; threshold chosen on the calibration split.
- **Exact Shapley explanations** (2^7 coalitions, additivity error ≈ 0).
- **Fairness audit** by Gender and Major, plus a Gender ablation; Gender is excluded from the model (no accuracy loss).
- **Out-of-distribution and consistency warnings** on every prediction and batch row.
- **Model card** endpoint and UI, **live SQL** cohort slicers/brackets/percentiles, optional UCI benchmark script, hardened auth, CI frontend syntax check.

## 3. Results (synthetic data, n = 5,000, test n = 1,000)

| Model | CV MAE | Test MAE | Test R² |
|---|---|---|---|
| Linear / Ridge | 0.0959 | 0.0953 | 0.935 |
| Gradient Boosting | 0.0991 | 0.0993 | 0.930 |
| Random Forest | 0.1003 | 0.1025 | 0.927 |
| HistGradientBoosting | 0.1016 | 0.1030 | 0.926 |
| Baseline: Final = Previous CGPA | n/a | 0.1251 | 0.889 |
| Baseline: mean | n/a | 0.3844 | 0.000 |

Test MAE 0.0953 (95% bootstrap CI 0.0907 to 0.1001), 23.8% lower than the previous-CGPA baseline. Previous CGPA carries 86% of permutation importance. Risk classifier (logistic regression): 12 positives in test, recall 0.75 (Wilson 95% CI 0.47 to 0.91), precision 0.50, PR-AUC 0.71.

**Interpretation to say out loud:** a linear model wins because the simulation is linear. That is a statement about the generator, not about students. On real data, expect the real figures to differ.

## 4. Viva-ready answers

- *Why is R² so high?* Prior CGPA is the dominant predictor, and this dataset is synthetic. Beating the "same as last time" baseline by ~24% is the meaningful number.
- *Why conformal intervals?* Distribution-free, valid coverage with only exchangeability; checked on held-out data (94.2%).
- *Why calibrate?* Class-weighted models inflate probabilities; calibration cut Brier by ~4x so a displayed "20%" means about 20%.
- *Why Shapley over one-at-a-time perturbation?* Contributions sum exactly to prediction minus baseline and handle feature interactions fairly.
- *Why drop Gender?* Ablation shows zero accuracy gain; excluding it avoids direct use of a protected attribute. Audit still reports per-group error.
- *Limitations to volunteer:* synthetic data, risk label is a project assumption, tiny positive count, SQLite is the verified database path (PostgreSQL user/goal queries use `?` placeholders and are untested), in-memory login throttling is per process.

## 5. Suggested next steps

1. Train on the real dataset and replace section 3 with its numbers. 2. Run the UCI benchmark. 3. Port user/goal queries to PostgreSQL placeholders. 4. Add temporal validation if multi-semester data becomes available.
