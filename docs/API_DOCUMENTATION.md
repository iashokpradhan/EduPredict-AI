# API Documentation — EduPredict AI v2.0

> **Project:** EduPredict AI 2.0 — B.Tech CSE Capstone, IILM University
> **API Version:** v1 | **Date:** 2025

---

## Base URLs

| Environment | URL |
|---|---|
| Local Development | `http://127.0.0.1:8000` |
| Production (Render) | `https://edupredict-ai-8wfy.onrender.com` |

---

## Authentication

EduPredict AI uses **JWT Bearer Token** authentication.

- Passwords are hashed using **PBKDF2-SHA256**.
- Tokens are issued on successful login via `POST /api/v1/auth/login`.
- Protected endpoints require the header: `Authorization: Bearer <access_token>`

---

## Endpoint Reference

---

### 🏥 Health

#### `GET /health`
> Auth: ❌ Not required

Returns basic service health status.

**Response:**
```json
{
  "status": "ok",
  "cold_start_ready": true,
  "db_backend": "sqlite",
  "startup_latency_ms": 142.5
}
```

---

#### `GET /api/v1/health`
> Auth: ❌ Not required

Identical to `GET /health`. Versioned alias for integration testing.

**Response:** Same schema as `/health`.

---

### 🔮 Prediction

#### `POST /api/v1/predict`
**Alias:** `POST /api/predict`
> Auth: ❌ Not required

Predicts a student's CGPA and returns a conformal prediction interval, risk flag, and academic twin peers.

**Request Body:**
```json
{
  "name": "string",
  "attendance_pct": 85.0,
  "study_hours_per_day": 4.5,
  "sleep_hours": 7.0,
  "social_hours_week": 10.0,
  "previous_cgpa": 3.2,
  "sessional_score_pct": 72.0,
  "gender": "Male | Female | Other",
  "major": "CS | Engineering | Business | Mathematics | Psychology",
  "cold_start_mode": false
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `name` | string | ✅ | Student identifier (not stored) |
| `attendance_pct` | float | ✅ | 0–100 |
| `study_hours_per_day` | float | ✅ | Hours per day |
| `sleep_hours` | float | ✅ | Hours per night |
| `social_hours_week` | float | ✅ | Social/leisure hours per week |
| `previous_cgpa` | float | ✅* | 0.0–4.0; *not required in cold_start_mode |
| `sessional_score_pct` | float | ✅* | 0–100; *not required in cold_start_mode |
| `gender` | string | ✅ | Male / Female / Other |
| `major` | string | ✅ | Academic major |
| `cold_start_mode` | boolean | ❌ | Default: false |

**Response:**
```json
{
  "predicted_cgpa": 3.47,
  "prediction_interval_90": {
    "lower": 3.2888,
    "upper": 3.6512
  },
  "risk_flag": false,
  "model_used": "gradient_boosting_full",
  "academic_twins": [
    { "student_id": "...", "cgpa": 3.45, "similarity_score": 0.97 }
  ],
  "cold_start_comparison_cgpa": null
}
```

> **Note:** When `cold_start_mode=true`, `model_used` becomes `"gradient_boosting_cold_start"`, the prediction interval widens to ±0.7466, and `cold_start_comparison_cgpa` returns the full-model estimate (if academic features are separately available).

---

### ⚠️ Risk

#### `POST /api/v1/risk`
> Auth: ❌ Not required

Returns a calibrated at-risk probability and a human-readable risk tier from the Platt-calibrated Logistic Regression classifier.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
```json
{
  "risk_prob": 0.073,
  "risk_tier": "Low",
  "confidence": 0.927,
  "cold_start_mode": false
}
```

| `risk_tier` | `risk_prob` Range |
|---|---|
| Critical | ≥ 0.75 |
| High | 0.50 – 0.74 |
| Moderate | 0.25 – 0.49 |
| Low | < 0.25 |

---

### 📋 Recommendations

#### `POST /api/v1/recommendations`
> Auth: ❌ Not required

Returns AI-generated academic improvement recommendations based on input features and predicted CGPA.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
```json
{
  "recommendations": [
    "Increase daily study hours from 4.5 to 6 for projected +0.2 CGPA improvement.",
    "Attendance is above 85% — maintain consistency to protect sessional score eligibility."
  ],
  "priority": "Medium"
}
```

---

#### `POST /api/v1/study-plan`
> Auth: ❌ Not required

Generates a personalized weekly study plan given current metrics and academic goals.

**Request Body:** Same schema as `/api/v1/predict` with optional `target_cgpa` field.

**Response:**
```json
{
  "study_plan": {
    "Monday": "Mathematics — 2h, Computer Networks — 1.5h",
    "Tuesday": "...",
    ...
  },
  "weekly_total_hours": 24.5,
  "notes": "Plan optimized for target CGPA 3.7"
}
```

---

#### `POST /api/v1/analyze`
> Auth: ❌ Not required

Performs a holistic academic analysis — correlating attendance, study hours, sleep, and social time against predicted outcomes.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
```json
{
  "analysis": {
    "attendance_impact": "High",
    "study_efficiency_score": 72.4,
    "risk_drivers": ["Low attendance", "High social hours"],
    "strengths": ["Good sleep hygiene", "Strong sessional scores"]
  }
}
```

---

#### `POST /api/v1/simulate`
> Auth: ❌ Not required

Runs what-if scenarios: returns predicted CGPA for a range of modified input values, enabling students to explore improvement trajectories.

**Request Body:** Extends the base predict schema with a `simulate_field` and `simulate_range` array.

**Response:**
```json
{
  "simulations": [
    { "attendance_pct": 70, "predicted_cgpa": 3.10 },
    { "attendance_pct": 80, "predicted_cgpa": 3.35 },
    { "attendance_pct": 90, "predicted_cgpa": 3.55 }
  ]
}
```

---

#### `GET /api/v1/presets`
> Auth: ❌ Not required

Returns preset student profiles for demonstration or quick-start use cases.

**Response:**
```json
{
  "presets": [
    { "label": "High Achiever", "attendance_pct": 95, "study_hours_per_day": 6, ... },
    { "label": "At-Risk Student", "attendance_pct": 60, "study_hours_per_day": 2, ... }
  ]
}
```

---

### 📊 Analytics

#### `GET /api/v1/analytics/cohort`
> Auth: ❌ Not required

Star Schema cohort query — returns aggregate statistics for a filtered student cohort.

**Query Parameters:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `major` | string | ❌ | Filter by academic major |
| `min_attendance` | float | ❌ | Minimum attendance percentage filter |
| `at_risk_only` | boolean | ❌ | Return only at-risk students |

**Response:**
```json
{
  "cohort_size": 342,
  "avg_cgpa": 3.18,
  "avg_attendance": 83.4,
  "at_risk_count": 47,
  "at_risk_pct": 13.74,
  "cluster_distribution": { "0": 156, "1": 112, "2": 74 }
}
```

---

#### `GET /api/v1/analytics/powerbi-summary`
> Auth: ❌ Not required

Returns a Power BI-compatible summary payload with key KPIs for dashboard ingestion.

**Response:** Flat JSON object with KPI fields (avg CGPA, risk rate, cohort size, cluster counts, etc.).

---

#### `GET /api/v1/analytics/history`
> Auth: ✅ Required (Bearer Token)

Returns the authenticated student's prediction history.

**Response:**
```json
{
  "history": [
    { "timestamp": "2025-01-10T14:22:00Z", "predicted_cgpa": 3.45, "risk_flag": false },
    ...
  ]
}
```

---

#### `POST /api/v1/analytics/trajectory`
> Auth: ❌ Not required

Computes a projected academic trajectory across future semesters given current inputs and an optional improvement plan.

**Request Body:** Base predict schema + `semesters_ahead` (int, default 2).

**Response:**
```json
{
  "trajectory": [
    { "semester": 1, "projected_cgpa": 3.47 },
    { "semester": 2, "projected_cgpa": 3.59 }
  ]
}
```

---

### 🔍 Explainability

#### `POST /api/v1/explain`
> Auth: ❌ Not required

Returns SHAP feature importance values for a given prediction — per-feature contribution to the CGPA output.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
```json
{
  "shap_values": {
    "previous_cgpa": 0.412,
    "sessional_score_pct": 0.284,
    "attendance_pct": 0.153,
    "study_hours_per_day": 0.091,
    "sleep_hours": -0.021,
    "social_hours_week": -0.038,
    "gender": 0.003,
    "major": 0.016
  },
  "base_value": 3.12,
  "predicted_cgpa": 3.47
}
```

> **Note:** SHAP values are computed using TreeExplainer on the Gradient Boosting model. Positive values push the prediction above the base value; negative values pull it below.

---

#### `POST /api/v1/counterfactual`
**Alias:** `POST /api/counterfactual`
> Auth: ❌ Not required

Returns the minimum feature changes needed to move a student out of the at-risk zone, subject to wellbeing constraints.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
```json
{
  "optimal_scenario": {
    "attendance_pct": 85.0,
    "study_hours_per_day": 5.5,
    "sleep_hours": 7.5
  },
  "recommended_sleep_hours": 7.5,
  "wellbeing_guard_active": true,
  "counterfactual_cgpa": 3.52,
  "changes_required": {
    "attendance_pct": "+10.0",
    "study_hours_per_day": "+1.0",
    "sleep_hours": "+0.5"
  }
}
```

> **Note:** `wellbeing_guard_active=true` means the optimizer enforced a minimum sleep constraint (≥7h) and a maximum study-hours constraint to prevent burnout-inducing recommendations.

---

### 🛠️ Diagnostics

#### `GET /api/v1/models/diagnostics`
**Alias:** `GET /api/ml/diagnostics`
> Auth: ❌ Not required

Returns the full v2_suite ML diagnostics payload — regression benchmarks, classification benchmarks, cold-start results, fairness audit, and clustering metrics.

**Response:** Complete `v2_diagnostics.json` payload including:
- `regression_benchmarks` (CV + test metrics for all models)
- `classification_benchmarks` (ROC-AUC, PR-AUC, Brier, ECE)
- `cold_start_benchmarks`
- `conformal_intervals`
- `fairness_audit` (gender + major)
- `clustering` (k-means profiles, silhouette, PCA variance)
- `psi_baseline` (feature drift baselines)

---

#### `GET /api/v1/models/benchmark-comparison`
> Auth: ❌ Not required

Returns a simplified benchmark comparison table suitable for rendering in dashboards or reports.

**Response:**
```json
{
  "regression": [ { "model": "Gradient Boosting", "test_r2": 0.9536, "test_mae": 0.0965, "selected": true }, ... ],
  "classification": [ { "model": "LR (Platt Calibrated)", "roc_auc": 0.9932, "brier": 0.0079, "selected": true }, ... ]
}
```

---

### 👩‍🏫 Faculty

#### `GET /api/v1/faculty/sample-template`
> Auth: ❌ Not required

Returns a CSV template for faculty batch uploads, with column headers matching the expected batch-screen schema.

**Response:** `Content-Type: text/csv` — downloadable CSV template file.

---

#### `POST /api/v1/faculty/batch-screen`
**Alias:** `POST /api/batch/screen`
> Auth: ❌ Not required

Accepts a CSV file or JSON array of student records and returns batch CGPA predictions, risk flags, plus a PSI drift report and data quality summary.

**Request:** `multipart/form-data` with a `file` field (CSV), or `application/json` array.

**Response:**
```json
{
  "predictions": [
    { "name": "Student A", "predicted_cgpa": 3.45, "risk_flag": false, "risk_tier": "Low" },
    ...
  ],
  "drift_report": {
    "attendance_pct": { "psi": 0.04, "status": "Stable" },
    "study_hours_per_day": { "psi": 0.12, "status": "Moderate Drift" },
    "previous_cgpa": { "psi": 0.02, "status": "Stable" },
    "sleep_hours": { "psi": 0.07, "status": "Stable" }
  },
  "data_quality": {
    "total_records": 150,
    "missing_values": 3,
    "invalid_records": 1,
    "processed_records": 149
  }
}
```

---

### 🔔 Alerts

#### `POST /api/v1/alerts/send-warning`
> Auth: ❌ Not required

Sends an at-risk warning alert (email/notification) for a specified student.

**Request Body:**
```json
{
  "student_name": "string",
  "student_email": "string",
  "risk_tier": "High",
  "predicted_cgpa": 2.85,
  "advisor_email": "string"
}
```

**Response:**
```json
{ "status": "sent", "message": "Warning dispatched to advisor and student." }
```

---

#### `POST /api/v1/alerts/preview`
> Auth: ❌ Not required

Returns a preview of the alert message that would be sent, without actually dispatching it.

**Request Body:** Same as `/alerts/send-warning`.

**Response:**
```json
{ "preview_subject": "...", "preview_body": "..." }
```

---

### 🔐 Authentication

#### `POST /api/v1/auth/register`
> Auth: ❌ Not required

Registers a new user account.

**Request Body:**
```json
{ "username": "string", "email": "string", "password": "string", "role": "student | faculty | admin" }
```

**Response:**
```json
{ "message": "User registered successfully.", "user_id": "uuid" }
```

---

#### `POST /api/v1/auth/login`
> Auth: ❌ Not required

Authenticates a user and returns a JWT access token.

**Request Body:**
```json
{ "email": "string", "password": "string" }
```

**Response:**
```json
{ "access_token": "eyJ...", "token_type": "bearer", "expires_in": 3600 }
```

---

#### `POST /api/v1/auth/firebase-login`
> Auth: ❌ Not required

Authenticates using a Firebase ID token (for OAuth/social login flows).

**Request Body:**
```json
{ "firebase_id_token": "string" }
```

**Response:** Same as `/auth/login` — returns a local JWT `access_token`.

---

#### `GET /api/v1/auth/me`
> Auth: ✅ Required (Bearer Token)

Returns the profile of the currently authenticated user.

**Response:**
```json
{ "user_id": "uuid", "username": "string", "email": "string", "role": "student", "created_at": "2025-01-01T00:00:00Z" }
```

---

#### `POST /api/v1/auth/goals`
> Auth: ✅ Required (Bearer Token)

Creates or updates the authenticated student's academic goals.

**Request Body:**
```json
{ "target_cgpa": 3.7, "target_attendance": 90.0, "semester": "2025-Spring" }
```

**Response:**
```json
{ "message": "Goals saved.", "goals": { ... } }
```

---

#### `GET /api/v1/auth/goals`
> Auth: ✅ Required (Bearer Token)

Retrieves the authenticated student's saved academic goals.

**Response:**
```json
{ "goals": { "target_cgpa": 3.7, "target_attendance": 90.0, "semester": "2025-Spring" } }
```

---

### 📍 Checkpoints (Longitudinal Tracking)

#### `POST /api/v1/checkpoints`
> Auth: ❌ Not required

Creates a longitudinal checkpoint recording a student's current metrics at a specific semester week.

**Request Body:**
```json
{
  "student_ref": "string",
  "semester_week": 8,
  "attendance_pct": 83.0,
  "study_hours_per_day": 4.5,
  "sleep_hours": 7.0,
  "cgpa_snapshot": 3.3
}
```

**Response:**
```json
{ "checkpoint_id": "uuid", "created_at": "2025-03-01T10:00:00Z" }
```

---

#### `GET /api/v1/checkpoints/{student_ref}`
> Auth: ❌ Not required

Returns all checkpoints for a given student reference, plus computed velocity metrics.

**Path Parameter:** `student_ref` — student identifier string.

**Response:**
```json
{
  "student_ref": "john_doe_cs21",
  "checkpoints": [
    { "semester_week": 4, "attendance_pct": 80.0, "cgpa_snapshot": 3.1 },
    { "semester_week": 8, "attendance_pct": 83.0, "cgpa_snapshot": 3.3 }
  ],
  "attendance_velocity": "+0.75% per week",
  "cgpa_velocity": "+0.05 per week"
}
```

---

### 🎫 Interventions (Advisor Workflow)

#### `POST /api/v1/interventions`
> Auth: ❌ Not required

Creates an intervention ticket for a student flagged as at-risk.

**Request Body:**
```json
{
  "student_ref": "string",
  "risk_tier": "High",
  "reason": "string",
  "advisor_id": "string"
}
```

**Response:**
```json
{
  "ticket_id": "INT-2025-0042",
  "status": "Open",
  "created_at": "2025-03-15T09:30:00Z"
}
```

---

#### `GET /api/v1/interventions`
> Auth: ❌ Not required

Lists all intervention tickets in the system.

**Response:**
```json
{
  "tickets": [
    { "ticket_id": "INT-2025-0042", "student_ref": "...", "status": "Open", "risk_tier": "High", "created_at": "..." },
    ...
  ],
  "total": 15
}
```

---

#### `PATCH /api/v1/interventions/{ticket_id}`
> Auth: ❌ Not required

Updates the status or advisor notes for an existing intervention ticket.

**Path Parameter:** `ticket_id` — e.g., `INT-2025-0042`

**Request Body:**
```json
{ "status": "In Progress | Resolved | Closed", "advisor_notes": "string" }
```

**Response:**
```json
{ "ticket_id": "INT-2025-0042", "status": "In Progress", "updated_at": "2025-03-16T11:00:00Z" }
```

---

### 🤖 Counselor

#### `POST /api/v1/counselor/chat`
> Auth: ❌ Not required

AI Academic Counselor powered by **Gemini 2.0 Flash** with deterministic rule-based fallback for edge cases.

**Request Body:**
```json
{
  "message": "I'm struggling with my attendance. What should I do?",
  "student_context": { "attendance_pct": 68, "predicted_cgpa": 2.9, "risk_tier": "High" }
}
```

**Response:**
```json
{
  "reply": "Your attendance of 68% is below the 75% minimum threshold...",
  "source": "gemini-2.0-flash | deterministic-fallback",
  "suggestions": ["Schedule a meeting with your advisor", "Set attendance reminders"]
}
```

---

#### `POST /api/v1/counselor/roadmap`
> Auth: ❌ Not required

Generates a semester-long academic improvement roadmap tailored to the student's current metrics and goals.

**Request Body:** Base predict schema + `target_cgpa`, `target_semester`.

**Response:**
```json
{
  "roadmap": {
    "week_1_4": "Focus on attendance recovery to ≥85%",
    "week_5_8": "Increase study hours to 5h/day, review sessional preparation",
    "week_9_12": "Maintain gains, focus on exam revision strategy"
  },
  "projected_cgpa": 3.4
}
```

---

### 📚 Subjects

#### `POST /api/v1/subjects`
> Auth: ❌ Not required

Records subject-level performance data for a student.

**Request Body:**
```json
{
  "student_ref": "string",
  "subject_name": "Data Structures",
  "marks_obtained": 78,
  "max_marks": 100,
  "semester": "2025-Spring"
}
```

**Response:**
```json
{ "record_id": "uuid", "message": "Subject performance recorded." }
```

---

#### `GET /api/v1/subjects`
> Auth: ❌ Not required

Lists all subject performance records (optionally filtered by `student_ref` query param).

**Query Parameters:** `student_ref` (optional)

**Response:**
```json
{
  "records": [
    { "subject_name": "Data Structures", "marks_obtained": 78, "semester": "2025-Spring" },
    ...
  ]
}
```

---

### 🛡️ Admin

#### `GET /api/v1/admin/overview`
> Auth: ✅ Required (Bearer Token — **admin role**)

Returns a system-wide overview including total users, total predictions, active at-risk count, and system health indicators.

**Response:**
```json
{
  "total_users": 512,
  "total_predictions": 4832,
  "active_at_risk": 73,
  "system_health": "ok",
  "model_version": "v2.0",
  "db_backend": "sqlite"
}
```

> [!CAUTION]
> This endpoint requires a JWT token with `role: admin`. Non-admin tokens receive a 403 Forbidden response.

---

### 📄 Export

#### `POST /api/v1/export/dossier-pdf`
**Alias:** `POST /api/export/dossier-pdf`
> Auth: ❌ Not required

Generates and returns a comprehensive student academic dossier as a PDF document.

**Request Body:** Same schema as `/api/v1/predict`.

**Response:**
- `Content-Type: application/pdf`
- Body: Raw PDF bytes

The dossier includes: predicted CGPA, prediction interval, risk tier, SHAP feature importance chart, recommendations, cluster profile, and study plan summary.

---

## Error Reference

| HTTP Status | Meaning |
|---|---|
| 200 | Success |
| 400 | Bad Request — invalid or missing input fields |
| 401 | Unauthorized — missing or invalid Bearer token |
| 403 | Forbidden — insufficient role permissions |
| 404 | Not Found — resource does not exist |
| 422 | Unprocessable Entity — validation error (FastAPI/Pydantic) |
| 500 | Internal Server Error — model or pipeline failure |

---

## Rate Limits

No rate limiting is enforced in the local development environment. The Render production deployment may apply platform-level rate limits during high-traffic periods.

---

## OpenAPI / Swagger UI

Interactive API documentation is available at:
- Local: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Production: [https://edupredict-ai-8wfy.onrender.com/docs](https://edupredict-ai-8wfy.onrender.com/docs)

ReDoc alternative: `/redoc`

---

*API documentation for EduPredict AI v2.0. For integration support, contact the IILM CSE Capstone team.*
