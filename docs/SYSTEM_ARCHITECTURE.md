# EduPredict AI 2.0 — System Architecture

> **Project:** Explainable ML-Based Student Performance Prediction and Early Academic Intervention System
> **Institution:** IILM University | Final-Year B.Tech CSE Capstone

---

## 1. System Overview

EduPredict AI 2.0 is a full-stack, production-grade academic intelligence platform that predicts student CGPA and dropout risk using an ensemble of machine-learning models, provides explainable AI insights via SHAP, surfaces counterfactual "what-if" guidance through a Powell optimizer, pairs each at-risk student with their three closest academic twins via KNN, and automates early intervention workflows for academic advisors.

The system is designed for multi-role access (students and administrators), ships with a JWT-secured REST API (50+ endpoints), a server-side PDF dossier generator, a conversational AI counselor backed by Google Gemini 2.0 Flash (with a deterministic fallback), and a data-drift detection engine using Population Stability Index (PSI).

---

## 2. Technology Stack

| Layer | Technology |
|---|---|
| **Backend Runtime** | Python 3.11+ |
| **API Framework** | FastAPI + Uvicorn (ASGI) |
| **ML Core** | scikit-learn 1.4+, SHAP, joblib |
| **Database (Local/Fallback)** | SQLite 3 |
| **Database (Production)** | PostgreSQL 15+ |
| **Frontend** | Vanilla HTML5 / CSS3 / ES6 JavaScript, Chart.js |
| **Authentication** | JWT — python-jose (HS256), bcrypt / PBKDF2-SHA256 |
| **PDF Generation** | fpdf2 2.9.0 |
| **AI Counselor** | Google Gemini 2.0 Flash API + deterministic fallback |
| **Containerisation** | Docker (multi-stage build) |
| **Cloud Hosting** | Render (auto-deploy) |
| **CI/CD** | GitHub Actions |

---

## 3. Component Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Browser / Client                           │
│               frontend/index.html  (SPA)                        │
│        HTML5 · CSS3 · ES6 JS · Chart.js · Fetch API            │
└───────────────────────────┬─────────────────────────────────────┘
                            │  HTTPS / REST (JSON)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FastAPI Application                           │
│                      src/api.py                                 │
│          50+ endpoints · JWT middleware · CORS                  │
└──┬──────────┬──────────┬──────────┬──────────┬─────────────────┘
   │          │          │          │          │
   ▼          ▼          ▼          ▼          ▼
ML Pipeline  Auth    Recommender  Drift      PDF / AI
src/ml_v2   src/auth  src/        Engine     Dossier
.py         .py       recommender src/drift  src/pdf_
models/*.          _v2.py        _and_       dossier.py
joblib             KNN Twins +   quality.py  fpdf2
SHAP               Powell Opt.   PSI Comp.
                                            src/ai_
                                            counselor.py
                                            Gemini API /
                                            Deterministic
                                            Fallback
   │          │          │          │          │
   └──────────┴──────────┴──────────┴──────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │     Database Layer       │
              │       src/db.py          │
              │  SQLite (dev/fallback)   │
              │  PostgreSQL (production) │
              └─────────────────────────┘
```

### Component Responsibilities

| Component | File | Responsibility |
|---|---|---|
| REST API | `src/api.py` | 50+ endpoints, request routing, JWT enforcement, RBAC |
| ML Pipeline | `src/ml_v2.py` | Model training, SHAP explanations, conformal prediction |
| Recommender | `src/recommender_v2.py` | KNN academic twins, Powell counterfactual optimizer |
| Drift Engine | `src/drift_and_quality.py` | PSI-based feature drift detection, data quality scoring |
| AI Counselor | `src/ai_counselor.py` | Gemini 2.0 Flash prompting, deterministic fallback logic |
| PDF Dossier | `src/pdf_dossier.py` | Server-side PDF generation via fpdf2, binary response |
| Auth | `src/auth.py` | PBKDF2-SHA256 hashing, JWT issue/verify, RBAC helpers |
| DB Layer | `src/db.py` | Parameterized queries, dual-DB compatibility, migrations |

---

## 4. Directory Structure

```
EduPredict-AI/
├── src/
│   ├── api.py                      # FastAPI application, 50+ endpoints
│   ├── db.py                       # Database layer (SQLite + PostgreSQL)
│   ├── ml_v2.py                    # EduPredict 2.0 ML training suite
│   ├── recommender_v2.py           # Academic twins + counterfactual optimizer
│   ├── drift_and_quality.py        # PSI drift detection
│   ├── ai_counselor.py             # Gemini + deterministic AI counselor
│   ├── pdf_dossier.py              # Server-side PDF generation
│   └── auth.py                     # JWT + RBAC authentication
├── models/
│   ├── final_cgpa_regression.joblib         # Primary GB Regressor (R²=0.9536)
│   ├── experimental_risk_classifier.joblib  # Platt-Calibrated LR (ROC-AUC=0.9932)
│   ├── cold_start_regression.joblib         # Behavioral cold-start regression
│   ├── cold_start_risk_classifier.joblib    # Behavioral cold-start classifier
│   ├── twins_and_psi.joblib                 # KNN Academic Twins + PSI baseline
│   └── v2_diagnostics.json                  # Full ML evaluation metrics
├── data/
│   └── raw/Student_data.csv                 # 5,000-student dataset
├── frontend/
│   └── index.html                           # Complete SPA frontend
├── tests/                                   # 69 automated tests
├── docs/                                    # Documentation suite
├── sql/                                     # Database migrations
├── Dockerfile                               # Docker deployment config
└── .github/
    └── workflows/
        └── ci.yml                           # CI/CD pipeline
```

---

## 5. ML Pipeline Architecture

### Dataset

| Property | Value |
|---|---|
| Students | 5,000 |
| Features | 12 |
| Target — Regression | CGPA (continuous, 0–4 scale) |
| Target — Classification | y_risk (binary: 0 = not at risk, 1 = at risk) |

### Input Features

| # | Feature | Type |
|---|---|---|
| 1 | Attendance_Pct | Numeric (0–100) |
| 2 | Study_Hours_Per_Day | Numeric |
| 3 | Sleep_Hours | Numeric |
| 4 | Social_Hours_Week | Numeric |
| 5 | Previous_CGPA | Numeric (0–4) |
| 6 | Sessional_Score_Pct | Numeric (0–100) |
| 7 | Gender | Categorical |
| 8 | Major | Categorical |
| 9 | Extracurricular_Activities | Categorical (Yes/No) |
| 10 | Internet_Access_at_Home | Categorical (Yes/No) |
| 11 | Tutoring_Sessions_per_Month | Numeric |
| 12 | Family_Income_Level | Categorical (Low/Medium/High) |

### Preprocessing Pipeline

```
Raw Features
    │
    ├── Numeric Features → StandardScaler
    └── Categorical Features → OneHotEncoder (handle_unknown='ignore')
                │
        ColumnTransformer
                │
        Scaled / Encoded Feature Matrix
```

### Model Registry

| Model File | Algorithm | Key Metric | Use Case |
|---|---|---|---|
| `final_cgpa_regression.joblib` | Gradient Boosting Regressor | R² = 0.9536 | Full-feature CGPA prediction |
| `experimental_risk_classifier.joblib` | Platt-Calibrated Logistic Regression | ROC-AUC = 0.9932 | Full-feature risk classification |
| `cold_start_regression.joblib` | Gradient Boosting Regressor | — | Behavioral-only cold-start CGPA |
| `cold_start_risk_classifier.joblib` | Logistic Regression | — | Behavioral-only cold-start risk |
| `twins_and_psi.joblib` | KNN + PSI statistics | — | Academic twin matching, drift baselines |

### Training Protocol

- **Split:** 80% train / 20% test, stratified on y_risk
- **Cross-validation — Regression:** 5-Fold CV (R², MAE, RMSE reported)
- **Cross-validation — Classification:** Stratified 5-Fold CV (ROC-AUC, F1, precision, recall)
- **Conformal Prediction:** Split-conformal on a held-out calibration set within the training fold; outputs per-student prediction intervals at 90% coverage

### Explainability

- **SHAP TreeExplainer** applied to the Gradient Boosting regressor
- Per-student waterfall plots (top 6 features)
- Global feature importance ranking
- All SHAP values returned through API for client-side rendering via Chart.js

---

## 6. Database Schema (Key Tables)

| Table | Purpose |
|---|---|
| `users` | Authentication and role management |
| `prediction_logs` | Every ML prediction event |
| `student_checkpoints` | Longitudinal tracking at weeks 0, 4, 8, 12 |
| `intervention_tickets` | Advisor workflow — format INT-YYYY-XXXX |
| `subject_performance` | Per-subject marks and weakness flags |
| `audit_logs` | Security event logging |
| `dim_academic_calendar` | Kimball Star Schema calendar dimension |

**Power BI / Analytics Views:**
- `v_powerbi_prediction_logs` — fact table view
- `v_powerbi_intervention_kpis` — KPI summary
- `v_powerbi_academic_facts` — fact + student dimension join
- `v_powerbi_student_dim` — student dimension
- `v_powerbi_major_aggregates` — aggregated metrics by major

See `docs/DATABASE_SCHEMA.md` for full column-level specifications.

---

## 7. Security Architecture

| Mechanism | Implementation |
|---|---|
| **Password Hashing** | PBKDF2-SHA256 (Python `hashlib`) |
| **Token Auth** | JWT HS256 via python-jose, configurable expiry |
| **RBAC** | `student` / `admin` roles; `require_admin_role()` FastAPI dependency |
| **Input Validation** | Pydantic models on all endpoints with range constraints |
| **XSS Prevention** | No `innerHTML` in frontend JS; DOMParser for safe parsing |
| **SQL Injection** | Parameterized queries throughout `src/db.py` |
| **Secret Management** | `SECRET_KEY`, `DATABASE_URL`, `GEMINI_API_KEY` via environment variables |
| **Audit Logging** | `log_audit_event()` called on all sensitive operations |

See `docs/SECURITY.md` for full security documentation.

---

## 8. Deployment Architecture

### Docker

```dockerfile
# Multi-stage build
# Stage 1: Train models
RUN python -m src.ml_v2        # Trains and serialises all .joblib models

# Stage 2: Serve
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Render Cloud

- Auto-deploy triggered on push to `main` branch
- Build command: `docker build .`
- Start command handled by Dockerfile CMD

### Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | Optional (SQLite fallback if absent) |
| `SECRET_KEY` | JWT signing secret | **Required** |
| `GEMINI_API_KEY` | Google Gemini 2.0 Flash API key | Optional (deterministic fallback if absent) |

### CI/CD — GitHub Actions (`.github/workflows/ci.yml`)

```
Push / PR to main
       │
       ▼
  Install deps (pip)
       │
       ▼
  Run 69 tests (pytest)
       │
       ▼
  Build Docker image
       │
       ▼
  Deploy to Render (on merge to main)
```

---

*Document version: 2.0 | Last updated: 2026-11*
