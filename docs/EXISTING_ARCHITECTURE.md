# Existing Architecture (`EXISTING_ARCHITECTURE.md`)

## 1. High-Level Topology
```
[Browser SPA: frontend/index.html + static/css/motion.css + static/js/interactions.js]
        │
        ▼ (HTTP/JSON REST APIs: /api/v1/*)
[FastAPI Server: src/api.py (uvicorn, port 8000 / $PORT)]
   ├── ML Inference & XAI: joblib pipelines (models/*.joblib), src/explainability.py
   ├── Rule Engines: src/recommendations.py, src/study_planner.py, src/advisor.py
   ├── Batch & Alerts: src/faculty_screening.py, src/email_alerts.py, src/trajectory.py
   ├── Auth & RBAC: src/auth.py (PBKDF2 + HS256 JWT)
   └── Persistence: src/db.py (SQLite data/edupredict.db or PostgreSQL via psycopg)
                    src/analytics_db.py (Aggregate telemetry)
```

## 2. Database Schema (Current)
Defined in `sql/002_edupredict_core_schema.sql` and `src/db.py::_init_sqlite_schema`:
- `students(student_id PK, gender, age, major, created_at)`
- `academic_records(record_id PK, student_id FK, attendance_pct, study_hours_per_day, previous_cgpa, sleep_hours, social_hours_week, final_cgpa, recorded_at)`
- `predictions(prediction_id PK, student_id FK, ..., predicted_cgpa, risk_probability, risk_label, created_at)`
- `recommendations_log(id PK, prediction_id FK, rule_id, title, action, why, created_at)`
- `usage_events(event_id PK, occurred_at, event_type, recommendation_rule_id, prediction_available, risk_available)`
- `users(user_id PK, email UNIQUE, hashed_password, full_name, role, student_id FK, created_at)`
- `saved_goals(goal_id PK, user_id FK, target_cgpa, action_plan_json, created_at)`

## 3. Existing Power BI Star Schema Views (`sql/004_powerbi_views.sql`)
- `v_powerbi_student_dim`
- `v_powerbi_academic_facts`
- `v_powerbi_major_aggregates`
- `v_powerbi_risk_summary`
- `v_powerbi_prediction_history`

## 4. Deployment Configuration
- **Docker (`Dockerfile`):** Multi-stage Python 3.12-slim build. Runs `src.build_models` if `data/raw/Student_data.csv` is present, otherwise `src.build_synthetic_demo_models`. Runs as non-root `edupredict` user.
- **Render (`render.yaml`):** Docker runtime, `healthCheckPath: /api/v1/health`, `PORT=10000`.
- **CI (`.github/workflows/ci.yml`):** Python 3.12, installs `requirements.txt`, builds synthetic demo models, runs `python -m unittest discover tests -v`.
