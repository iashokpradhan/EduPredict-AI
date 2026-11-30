# Testing Report

**Project:** EduPredict AI 2.0  
**Test Runner:** Python `unittest`  
**Command:** `python -m unittest discover tests -v`  
**Result:** ✅ `Ran 69 tests in 8.785s — OK (skipped=1)`

---

## 1. Test Suite Overview

| Property | Value |
|---|---|
| Total Tests | 69 |
| Passing | 68 |
| Skipped | 1 |
| Failing | 0 |
| Approximate Runtime | ~9 seconds |
| Test Runner | `python -m unittest discover tests -v` |

The test suite provides automated regression coverage over the ML pipeline, REST API, authentication, database layer, study planner, and all EduPredict 2.0 new features. Tests are designed to run in a self-contained environment using in-memory SQLite and synthetic demo models — no external services or API keys are required.

---

## 2. Test File Structure

```
tests/
└── unit/
    ├── test_api.py              # REST API route tests
    ├── test_auth.py             # Authentication & authorization tests
    ├── test_db.py               # Database layer tests
    ├── test_ml.py               # ML pipeline integrity tests
    ├── test_study_planner.py    # Study planner module tests
    └── test_v2_features.py      # EduPredict 2.0 new feature tests (3 classes, 3 tests)
```

---

## 3. Test File Descriptions

### 3.1 `tests/unit/test_api.py` — API Route Tests

Covers all primary REST API endpoints via FastAPI `TestClient`. Tests include:

- `POST /predict` — valid student payload returns `predicted_cgpa`, `risk_flag`, `prediction_interval_90`
- `POST /predict` — invalid/missing fields return HTTP 422
- `GET /health` — returns `{"status": "ok"}`
- `GET /cohort` — returns student list with optional filters
- `GET /cohort?major=CS&min_attendance=70` — cohort filter parameters work correctly
- `GET /student/{id}/dossier` — PDF response (Content-Type: `application/pdf`)
- `POST /interventions` — creates intervention ticket with INT-YYYY-XXXX format
- `PATCH /interventions/{id}` — lifecycle status transitions (open → in_progress → resolved)
- `GET /admin/diagnostics` — requires admin JWT; 401 without token, 403 with student token
- `GET /admin/drift` — PSI diagnostics endpoint

### 3.2 `tests/unit/test_auth.py` — Authentication Tests

Covers JWT-based authentication and RBAC:

- `POST /auth/register` — creates user, returns token
- `POST /auth/login` — valid credentials return JWT
- `POST /auth/login` — invalid credentials return HTTP 401
- Protected endpoint access with valid token → 200
- Protected endpoint access without token → 401
- Student-role token accessing admin endpoint → 403
- Admin-role token accessing admin endpoint → 200
- Token structure validation (header, payload, signature segments)

### 3.3 `tests/unit/test_db.py` — Database Layer Tests

Covers the database abstraction layer with in-memory SQLite:

- Student record creation and retrieval
- Intervention ticket CRUD operations
- Checkpoint insert and velocity retrieval
- Cohort query with filter parameters
- Schema initialization idempotency (run `init_db()` twice without error)
- Foreign key constraint enforcement
- Transaction rollback on error

### 3.4 `tests/unit/test_ml.py` — ML Pipeline Tests

Covers ML pipeline integrity, with emphasis on preventing data leakage:

| Test | Description |
|---|---|
| **Zero Target Leakage** | Validates that `StandardScaler` means were computed on the 80% training partition only. Checks scaler `mean_` values match statistics of training rows in an 80/20 stratified split. |
| **Pipeline Structure** | Asserts `named_steps["preprocessor"]` exists in the sklearn `Pipeline` object. |
| **Transformer Keys** | Asserts `named_transformers_["numeric"]` exists within the `ColumnTransformer`. |
| **Cold-Start Prediction** | Sends a payload without `Previous_CGPA`; asserts a valid CGPA float is returned. |
| **Conformal Interval Validity** | Asserts `lower < predicted_cgpa < upper` and interval width `<= 2 * q̂₉₀`. |
| **Model Persistence** | Saves model to disk with `joblib.dump`, reloads, and asserts identical predictions. |

### 3.5 `tests/unit/test_study_planner.py` — Study Planner Tests

Covers the rule-based and ML-guided study plan generator:

- Plan generation returns a weekly schedule dict with 7 day keys
- Subject slots sum to ≥ stated study hours
- **Wellbeing guard:** `recommended_sleep_hours >= 7.0` (counterfactual recommendation never violates sleep minimum)
- High-risk students receive intervention nudge in plan output
- Plan respects `extracurricular_activities` flag for weekend scheduling

### 3.6 `tests/unit/test_v2_features.py` — EduPredict 2.0 Feature Tests

Three test classes, each with focused coverage of new 2.0 capabilities:

**Class: `TestConformalPrediction`**
- Interval bounds present in prediction response
- `lower < predicted_cgpa < upper` ordering holds
- Interval width consistent with calibrated `q̂₉₀`

**Class: `TestFairnessAudit`**
- `v2_diagnostics` key present in `/admin/diagnostics` response
- `fairness_audit` subkey present with `gender` and `major` entries
- Demographic parity values are floats in [0, 1]

**Class: `TestDriftDetection`**
- Stable dataset (cloned training distribution) → PSI < 0.10
- Perturbed dataset (shifted attendance distribution) → PSI > 0.25
- PSI response includes `status` field with value `stable` / `moderate` / `significant`

---

## 4. Key Test Assertions Reference

| Test Scenario | Assertion |
|---|---|
| Zero target leakage | Scaler means match 80/20 stratified split training rows |
| Pipeline structure | `named_steps["preprocessor"]` exists |
| Column transformer | `named_transformers_["numeric"]` exists |
| XSS security | No `innerHTML` in `frontend/index.html` |
| Cold-start | Prediction returned without `Previous_CGPA` |
| Conformal interval | `lower < predicted < upper`, width ≤ 2×q̂₉₀ |
| Wellbeing guard | `recommended_sleep_hours >= 7.0` |
| PDF dossier | Response body starts with `%PDF-` |
| Fairness audit | `fairness_audit` keys present in `v2_diagnostics` |
| CGPA velocity | `velocity` field computed and returned |
| Intervention ticket | Ticket code matches `INT-\d{4}-\d{4}` regex |
| Intervention lifecycle | Status transitions: open → in_progress → resolved |
| Cohort filters | `major` and `min_attendance` query params filter correctly |
| Admin RBAC | 401 without token; 403 with student token |
| PSI stable | Stable dataset PSI < 0.10 |
| PSI perturbed | Perturbed dataset PSI > 0.25 |
| Data quality | Leakage warning detected when target column in features |

---

## 5. Test Execution

### Running All Tests

```bash
python -m unittest discover tests -v
```

### Running a Specific File

```bash
python -m unittest tests.unit.test_v2_features -v
python -m unittest tests.unit.test_ml -v
```

### Expected Output

```
test_conformal_interval_ordering (tests.unit.test_v2_features.TestConformalPrediction) ... ok
test_conformal_interval_width (tests.unit.test_v2_features.TestConformalPrediction) ... ok
test_fairness_audit_keys (tests.unit.test_v2_features.TestFairnessAudit) ... ok
...
----------------------------------------------------------------------
Ran 69 tests in 8.785s

OK (skipped=1)
```

### CI Integration

Tests run automatically via **GitHub Actions** (`.github/workflows/ci.yml`) on every push to `main` and every pull request. The CI pipeline:

1. Installs Python dependencies (`pip install -r requirements.txt`)
2. Builds synthetic demo ML models (`python -m src.ml_v2`)
3. Executes the full test suite
4. Fails the build if any test fails

---

## 6. Coverage Gaps

The following test categories are **not currently covered** and represent known gaps:

| Gap | Risk Level | Notes |
|---|---|---|
| **Browser / E2E Tests** | Medium | No Selenium or Playwright tests for the frontend UI |
| **Load / Performance Tests** | Medium | No Locust or k6 tests; API behavior under concurrent load is untested |
| **Adversarial ML Tests** | Low-Medium | No tests for adversarial inputs designed to manipulate predictions |
| **Contract Tests** | Low | No consumer-driven contract tests for API schema stability |
| **Integration Tests (Real DB)** | Low | All DB tests use in-memory SQLite; PostgreSQL-specific behavior untested |
| **LLM Response Validation** | Low | Gemini API responses are non-deterministic; fallback path tested only |

These gaps are acceptable for a capstone project scope but should be addressed before production deployment with real student data.
