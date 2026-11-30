# EduPredict AI — Codebase Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-11-29  
**Repository:** `https://github.com/iashokpradhan/EduPredict-AI`  
**Target Upgrade:** EduPredict AI 2.0  

---

## 1. Executive Summary
EduPredict AI is a functional FastAPI + scikit-learn + SQLite/PostgreSQL capstone platform with 66 automated `unittest` cases, Docker/Render deployment support, and a Navy/Cream/Coral single-page frontend. While core prediction, risk classification, rule-based study planning, and Power BI Star Schema views work, a full source-level audit reveals several critical gaps, technical debts, and opportunities to elevate the system to a research-grade 2.0 platform.

---

## 2. Verified Working Components
- **API Server (`src/api.py`):** 27 REST endpoints under `/api/v1/*` with Pydantic `ConfigDict(extra="forbid")` validation, static frontend serving, and graceful degraded mode when model artifacts are absent.
- **ML Pipeline (`src/build_regression_artifact.py`, `src/build_demo_risk_artifact.py`, `src/build_synthetic_demo_models.py`):**
  - Regression: Gradient Boosting Regressor (`models/final_cgpa_regression.joblib`, 5-fold CV MAE `0.0987` vs Dummy baseline `0.4120`).
  - Risk Classification: Logistic Regression (`models/experimental_risk_classifier.joblib`, 5-fold CV Recall `0.905`, Precision `0.297`, F1 `0.445`, threshold `Final_CGPA < 2.0`).
  - Zero target leakage: `Student_ID` and `Final_CGPA` are excluded; preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fitted inside training folds.
- **Database Layer (`src/db.py`, `src/analytics_db.py`, `sql/001..004*.sql`):** Dual-engine SQLite (`data/edupredict.db`) & PostgreSQL support with 6 tables (`students`, `academic_records`, `predictions`, `recommendations_log`, `usage_events`, `users`, `saved_goals`) and 5 Power BI views (`v_powerbi_student_dim`, `v_powerbi_academic_facts`, `v_powerbi_major_aggregates`, `v_powerbi_risk_summary`, `v_powerbi_prediction_history`).
- **Explainability & Triage (`src/explainability.py`, `src/faculty_screening.py`, `src/advisor.py`):** Marginal feature attribution relative to cohort baseline, CSV batch screening, and major-specific 4-week roadmaps.
- **Auth (`src/auth.py`):** PBKDF2-HMAC-SHA256 password hashing (100,000 iterations), HS256 JWT tokens, and `@iilm.edu` institutional domain validation.

---

## 3. Bugs, Vulnerabilities & Limitations Found
1. **Frontend Security Test Regression (`frontend/index.html`):**
   - `tests/unit/test_api_setup.py::test_missing_models_do_not_block_core_routes_or_frontend` fails (`64 passed, 1 skipped, 1 failed`) because `frontend/index.html` line ~3044 uses `.innerHTML = ...` for email preview parsing, violating `assertNotIn("innerHTML", page.text)`.
2. **Hardcoded Cohort Baselines & Diagnostics (`frontend/index.html` & `src/explainability.py`):**
   - `COHORT_BASELINE` in `src/explainability.py` is hardcoded; `view-diagnostics` in `frontend/index.html` displays static HTML benchmark numbers rather than fetching live persisted model metadata from `/api/v1/models/diagnostics`.
3. **Authentication & RBAC Gaps (`src/auth.py`, `src/api.py`):**
   - Default fallback secret `EDUPREDICT_AUTH_SECRET = "edupredict-capstone-jwt-secret-key-2026"` is hardcoded if env var is unset (acceptable for local demo, must warn/rotate in production).
   - No `admin` role enforcement or dedicated Admin/Faculty RBAC separation on cohort, audit, or batch endpoints (batch screening and cohort analytics are currently unauthenticated).
   - `/api/v1/auth/firebase-login` trusts client-supplied `email` without server-side Firebase Admin SDK token signature verification when Firebase isn't configured.
4. **ML Limitations:**
   - **Class Imbalance & Calibration:** Only 42 of 5,000 records (`0.84%`) have `Final_CGPA < 2.0` (8 positives in held-out test set). Classifier is uncalibrated (`CalibratedClassifierCV` not yet persisted in `build_demo_risk_artifact.py`), and `PR-AUC` / `F2-Score` / conformal prediction intervals are missing.
   - **No Cold-Start Model:** All predictions strictly require `Previous_CGPA`, blocking 1st-semester freshers.
   - **No Unsupervised Segmentation:** No K-Means clustering / PCA student profiling.
   - **No Data Drift Monitoring:** No Population Stability Index (PSI) or distribution shift check on uploaded CSV batches.
5. **Missing Core Functional Modules:**
   - No LLM-powered AI Academic Counselor (with structured ML context + safe fallback).
   - No Subject-wise performance analytics table/endpoints.
   - No longitudinal semester checkpoint tracking (`Week 0, 4, 8, 12`) or closed-loop advisor intervention ticket workflow.
   - No server-side PDF dossier export (`reportlab`/`fpdf2` not in `requirements.txt`).
   - No MLflow experiment tracking integration.
6. **Testing Environment:**
   - `pytest` is not installed in `.venv` (existing tests run via `python -m unittest discover tests -v`). `CI` in `.github/workflows/ci.yml` also runs `unittest`.
