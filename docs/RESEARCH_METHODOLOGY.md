# Research Methodology

**Project:** EduPredict AI 2.0  
**Institution:** IILM University  
**Team:** Ashok Pradhan, Rudraksh Mehra, Ayush Shukla  
**Mentors:** Dr. Vijaya Choudhary, Prof. Vaibhav Chauhan  

---

## 1. Research Problem

Traditional academic performance monitoring systems are reactive — faculty and advisors typically identify at-risk students only after grades have already declined significantly. There is a critical need for **early academic intervention systems** that can:

- Predict student outcomes before end-of-semester examinations
- Provide **explainable** (not black-box) predictions that faculty can trust and act on
- Flag students at-risk while there is still time for meaningful intervention
- Operate transparently, without perpetuating demographic bias

The core challenge is building a machine learning pipeline that is simultaneously **accurate**, **interpretable**, **fair**, and **uncertainty-aware** — properties rarely co-optimized in educational data mining literature.

---

## 2. Research Objectives

1. **Design and implement** a multi-model ML pipeline for CGPA prediction and binary risk classification using behavioral, academic, and demographic features.
2. **Achieve high predictive accuracy** on held-out test data (target: R² ≥ 0.90, MAE ≤ 0.15 CGPA points) using gradient-boosted ensemble methods.
3. **Integrate SHAP-based explainability** to provide per-student feature attribution, enabling interpretable, actionable insights for faculty advisors.
4. **Implement conformal prediction intervals** that provide statistically valid 90% coverage guarantees around CGPA point estimates.
5. **Conduct a fairness audit** across Gender and Major demographic subgroups to detect and report disparate treatment or outcome disparities.
6. **Develop a cold-start model** for first-year students who lack prior CGPA history, trained exclusively on behavioral and demographic features.
7. **Implement Population Stability Index (PSI)-based data drift detection** to monitor for distributional shift between training and inference populations.
8. **Build a full-stack advisory platform** (REST API + web UI) integrating prediction, intervention ticketing, PDF dossier generation, LLM counseling, and cohort analytics.

---

## 3. Methodology

### 3.1 Dataset

| Property | Value |
|---|---|
| Dataset Size | 5,000 student records |
| Data Type | Synthetic-realistic (programmatically generated with realistic correlations) |
| Feature Count | 12 input features |
| Target Variables | 2 (CGPA continuous + binary risk flag) |
| Train / Test Split | 80% train (4,000) / 20% test (1,000), stratified by risk flag |

Records were generated using controlled statistical distributions calibrated to educational research literature, ensuring realistic feature correlations (e.g., attendance positively correlated with CGPA, excessive social hours negatively correlated).

---

### 3.2 Feature Engineering

**Behavioral Features:**

| Feature | Engineering Notes |
|---|---|
| `Attendance_Pct` | Raw percentage; no transformation (already 0–100 scale) |
| `Study_Hours_Per_Day` | Daily average; directly used |
| `Sleep_Hours` | Daily average; non-linear relationship with performance hypothesized |
| `Social_Hours_Week` | Weekly total; potential negative predictor at high values |

**Academic Features:**

| Feature | Engineering Notes |
|---|---|
| `Previous_CGPA` | Strongest individual predictor; withheld in cold-start model |
| `Sessional_Score_Pct` | Internal exam score; correlated with final CGPA |

**Demographic / Resource Features:**

| Feature | Engineering Notes |
|---|---|
| `Gender` | One-hot encoded (Male / Female) |
| `Major` | One-hot encoded (5 categories) |
| `Extracurricular_Activities` | Binary encoded (Yes=1 / No=0) |
| `Internet_Access_at_Home` | Binary encoded |
| `Tutoring_Sessions_per_Month` | Integer count; treated as numeric |
| `Family_Income_Level` | Ordinal encoded (Low=0 / Medium=1 / High=2) |

All numeric features are standardized using `StandardScaler` fit **exclusively on the training partition** to prevent data leakage.

---

### 3.3 Target Variables

| Variable | Type | Derivation |
|---|---|---|
| `CGPA` | Continuous (0–4) | Direct regression target |
| `Risk_Flag` | Binary (0/1) | Threshold rule: `Risk_Flag = 1 if CGPA < 2.5 else 0` |

The 2.5 CGPA threshold aligns with common academic probation policies in Indian universities.

---

### 3.4 Validation Strategy

**Regression (CGPA Prediction):**
- **5-Fold Cross-Validation** on training set
- Folds are randomly split (non-stratified for regression)
- Metrics: MAE, RMSE, R² per fold; mean and std reported

**Classification (Risk Flag):**
- **Stratified 5-Fold Cross-Validation** on training set
- Stratification ensures each fold preserves the original ~2.5% minority class proportion
- Prevents folds where the minority class is absent or over-represented
- Metrics: F1, F2 (beta=2, recall-weighted), AUC-ROC per fold

**Final Model Selection:**
- Primary criterion: held-out test MAE/RMSE/R² (regression) and F2/AUC (classification)
- Secondary criterion: CV stability (low std across folds)
- Winner: **GradientBoostingRegressor** for CGPA; **GradientBoostingClassifier** for Risk_Flag

---

## 4. Explainability Approach: SHAP

**Method:** SHAP (SHapley Additive exPlanations) — game-theoretic feature attribution  
**Explainer Type:** `TreeExplainer` (exact, O(TLD²) for tree ensembles)

**Per-Student Output:**
- SHAP values for each of 12 features → contribution to predicted CGPA
- Positive SHAP = feature pushes prediction above baseline
- Negative SHAP = feature pushes prediction below baseline

**Aggregate Analysis:**
- Global feature importance: mean |SHAP value| across all training samples
- Dependence plots: SHAP value vs. feature value (reveals non-linearities)

**Faculty Use:**
Advisors see a plain-language summary: *"This student's low attendance (42%) is the top factor reducing predicted CGPA by 0.63 points."*

---

## 5. Fairness Framework

**Audit Subgroups:** Gender (Male / Female), Major (5 categories)

**Metrics Computed:**

| Metric | Definition | Ideal Value |
|---|---|---|
| **Demographic Parity Difference** | \|P(ŷ=1\|A=0) − P(ŷ=1\|A=1)\| | 0 |
| **Equal Opportunity Difference** | \|TPR(A=0) − TPR(A=1)\| | 0 |
| **Precision Parity** | \|PPV(A=0) − PPV(A=1)\| | 0 |

**Implementation:**
- Computed post-hoc on held-out test set
- Results stored in `v2_diagnostics.fairness_audit`
- Reported per subgroup pair (worst-case pair reported)

**Limitations Acknowledged:**
- Synthetic data may not capture real-world demographic distributions
- Small subgroup sizes inflate variance of fairness metrics

---

## 6. Conformal Prediction

**Method:** Split-Conformal Prediction (Inductive Conformal Prediction)

**Procedure:**
1. Train regression model on training set (80%)
2. Reserve a **calibration subset** (held-out portion of training set)
3. Compute nonconformity scores: `|y_true − ŷ|` on calibration set
4. Find the 90th percentile quantile `q̂₉₀` of nonconformity scores
5. For new test point: interval = `[ŷ − q̂₉₀, ŷ + q̂₉₀]`

**Coverage Guarantee:** ≥ 90% of true CGPAs fall within the reported interval (marginal coverage, distribution-free).

**Reported Interval Width:** ±0.1812 CGPA points (symmetric)

---

## 7. Cold-Start Ablation

**Motivation:** First-year students have no `Previous_CGPA`. The standard model cannot be used without imputation, which may be misleading.

**Solution:** A secondary `GradientBoostingRegressor` trained on 11 features (all except `Previous_CGPA`).

**Evaluation:**

| Metric | Full Model | Cold-Start Model |
|---|---|---|
| R² | 0.9536 | ~0.18 |
| MAE | ~0.05 | ~0.35 |

**Interpretation:** The sharp R² drop confirms that prior academic history is by far the strongest single predictor. Cold-start predictions carry high uncertainty and are presented with explicit uncertainty warnings in the UI.

---

## 8. Data Drift Detection (PSI)

**Method:** Population Stability Index (PSI)

**Formula:**

$$\text{PSI} = \sum_{i=1}^{10} \left( A_i - E_i \right) \cdot \ln\left(\frac{A_i}{E_i}\right)$$

Where:
- `Aᵢ` = proportion of actual (inference) data in bin i
- `Eᵢ` = proportion of expected (training) data in bin i
- 10 decile bins derived from training distribution

**Decision Thresholds:**

| PSI Range | Status | Action |
|---|---|---|
| < 0.10 | Stable | No action needed |
| 0.10 – 0.25 | Moderate Drift | Monitor closely |
| > 0.25 | Significant Drift | Trigger model retraining |

**Current Implementation:** PSI computed on `Attendance_Pct` as the primary sentinel feature. Future versions will compute PSI across all numeric features.

---

## 9. Ethical Considerations

- **Fairness Monitoring:** All predictions include a fairness audit. Faculty are shown if the model performs significantly differently across demographic subgroups.
- **No PII Storage:** The system stores only the features listed in the data dictionary. No names, ID numbers, or contact information are stored in the ML pipeline.
- **Human-in-the-Loop:** Model predictions are decision support, not decisions. All intervention tickets require human advisor confirmation. The system explicitly states in the UI: *"This prediction is a tool to assist advisors, not a final determination."*
- **Transparency:** SHAP explanations ensure predictions are never opaque. Every prediction is accompanied by feature attributions.
- **Consent Principle:** In a production deployment with real students, informed consent and institutional ethics board approval would be required.

---

## 10. Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| **Synthetic Dataset** | Model may not transfer to real IILM data without retraining | Retraining pipeline documented; real data integration is Future Scope |
| **Single Cross-Sectional Cohort** | No longitudinal validation across semesters | CGPA velocity checkpoints partially address this |
| **Class Imbalance (~2.5% at-risk)** | Low recall on minority class | F2 metric prioritizes recall; SMOTE deferred to avoid leakage |
| **No Adversarial Testing** | Model robustness to malicious inputs unknown | Input validation at API layer provides basic protection |
| **Synthetic Fairness Artifacts** | Equal Opportunity Difference of 1.0 for Major | Artifact of small synthetic subgroups, not necessarily a real-world finding |
