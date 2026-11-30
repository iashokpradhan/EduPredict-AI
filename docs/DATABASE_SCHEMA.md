# EduPredict AI 2.0 — Database Schema

> **Project:** EduPredict AI 2.0 | IILM University — B.Tech CSE Capstone
> **DB Layer:** `src/db.py` | **Migrations:** `sql/`

---

## 1. Dual Database Compatibility

EduPredict AI 2.0 supports both **SQLite** (local development and fallback) and **PostgreSQL** (production). Every table definition, query, and view is written to be compatible with both engines.

| Concern | SQLite | PostgreSQL |
|---|---|---|
| **Connection detection** | `DATABASE_URL` absent or `sqlite://` prefix | `DATABASE_URL` set to a `postgresql://` URI |
| **Auto-increment** | `INTEGER PRIMARY KEY AUTOINCREMENT` | `SERIAL PRIMARY KEY` |
| **Boolean** | `INTEGER` (0/1) | `BOOLEAN` |
| **Timestamps** | `TEXT` ISO-8601 | `TIMESTAMPTZ` |
| **JSON storage** | `TEXT` (serialised) | `JSONB` |
| **Parameterised queries** | `?` placeholder | `%s` placeholder |

The `src/db.py` layer abstracts these differences; application code uses a unified query interface.

---

## 2. Core Tables

---

### 2.1 `users`

Stores authentication credentials and role assignments for all platform users.

```sql
CREATE TABLE users (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,  -- Surrogate key
    username         TEXT NOT NULL UNIQUE,               -- Login identifier
    email            TEXT NOT NULL UNIQUE,               -- Contact / recovery
    hashed_password  TEXT NOT NULL,                      -- PBKDF2-SHA256 hash
    role             TEXT NOT NULL DEFAULT 'student',    -- 'student' | 'admin'
    created_at       TEXT NOT NULL                       -- ISO-8601 timestamp
);
```

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | PK, AUTOINCREMENT | Surrogate key |
| `username` | TEXT | NOT NULL, UNIQUE | Login handle |
| `email` | TEXT | NOT NULL, UNIQUE | Email address |
| `hashed_password` | TEXT | NOT NULL | PBKDF2-SHA256 digest |
| `role` | TEXT | NOT NULL, DEFAULT 'student' | RBAC role — `student` or `admin` |
| `created_at` | TEXT | NOT NULL | Account creation timestamp |

---

### 2.2 `prediction_logs`

Records every ML prediction event. Serves as the primary fact table for analytics.

```sql
CREATE TABLE prediction_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name  TEXT,              -- Free-text name or reference
    predicted_cgpa REAL,            -- Regressor output (0.0 – 4.0)
    risk_flag     INTEGER,           -- 1 = at risk, 0 = not at risk
    risk_prob     REAL,              -- Classifier calibrated probability (0.0 – 1.0)
    features_json TEXT,             -- Full input feature vector (JSON)
    created_at    TEXT NOT NULL      -- Prediction timestamp
);
```

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER PK | Surrogate key |
| `student_name` | TEXT | Student name or anonymised reference |
| `predicted_cgpa` | REAL | Gradient Boosting regressor output |
| `risk_flag` | INTEGER | Binary at-risk flag |
| `risk_prob` | REAL | Calibrated dropout-risk probability |
| `features_json` | TEXT | JSON-serialised 12-feature input vector |
| `created_at` | TEXT | ISO-8601 prediction timestamp |

---

### 2.3 `student_checkpoints`

Longitudinal tracking table. Each student receives one record per semester checkpoint (weeks 0, 4, 8, 12) enabling velocity and trend analysis.

```sql
CREATE TABLE student_checkpoints (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    student_ref           TEXT NOT NULL,       -- Anonymised student identifier
    semester_week         INTEGER NOT NULL,    -- 0, 4, 8, or 12
    attendance_pct        REAL,               -- Attendance percentage
    study_hours_per_day   REAL,               -- Self-reported study hours
    sleep_hours           REAL,               -- Self-reported sleep hours
    social_hours_week     REAL,               -- Social activity hours/week
    sessional_score_pct   REAL,               -- Mid-term sessional score %
    prev_cgpa             REAL,               -- CGPA from previous semester
    predicted_cgpa        REAL,               -- ML-predicted CGPA at checkpoint
    risk_prob             REAL,               -- Dropout risk probability
    recorded_at           TEXT NOT NULL        -- Checkpoint recording timestamp
);
```

**Checkpoint Schedule:**

| Week | Milestone |
|---|---|
| 0 | Semester start (baseline) |
| 4 | Early semester check-in |
| 8 | Mid-semester assessment |
| 12 | End-of-semester review |

**Computed Velocity Metrics** (derived at query time, not stored):

```
Attendance Velocity = (latest_attendance_pct − earliest_attendance_pct)
                      ÷ weeks_since_first_checkpoint

CGPA Velocity       = (latest_predicted_cgpa − earliest_predicted_cgpa)
                      ÷ weeks_since_first_checkpoint
```

Negative velocity flags a deteriorating trend and can automatically trigger an intervention ticket.

---

### 2.4 `intervention_tickets`

Advisor workflow management. Each ticket represents a formal intervention initiated for an at-risk student.

```sql
CREATE TABLE intervention_tickets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_code  TEXT NOT NULL UNIQUE,  -- Format: INT-YYYY-XXXX
    student_ref  TEXT NOT NULL,         -- Anonymised student reference
    status       TEXT NOT NULL,         -- See status enum below
    notes        TEXT,                  -- Advisor free-text notes
    created_at   TEXT NOT NULL,
    updated_at   TEXT
);
```

**Ticket Code Format:** `INT-YYYY-XXXX` where `YYYY` = year and `XXXX` = zero-padded sequential number within the year (e.g. `INT-2026-0042`).

**Status Lifecycle:**

```
Flagged
   │
   ▼
Alert Dispatched
   │
   ▼
Advisor Meeting Scheduled
   │
   ▼
Follow-Up Recorded
```

| Status | Meaning |
|---|---|
| `Flagged` | ML risk flag raised; ticket created |
| `Alert Dispatched` | Automated alert sent to advisor |
| `Advisor Meeting Scheduled` | Meeting confirmed in calendar |
| `Follow-Up Recorded` | Outcome recorded; ticket closed |

---

### 2.5 `subject_performance`

Per-subject academic performance tracking and weakness identification.

```sql
CREATE TABLE subject_performance (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    student_ref     TEXT NOT NULL,
    subject_code    TEXT NOT NULL,
    subject_name    TEXT,
    marks_obtained  REAL,
    max_marks       REAL,
    weakness_flag   INTEGER DEFAULT 0,  -- 1 = flagged as weak subject
    semester        TEXT,               -- e.g. 'Sem-5'
    recorded_at     TEXT NOT NULL
);
```

| Column | Type | Description |
|---|---|---|
| `weakness_flag` | INTEGER | 1 if marks_obtained/max_marks < threshold (typically 40%) |
| `subject_code` | TEXT | Institutional subject code |
| `semester` | TEXT | Semester label (e.g., Sem-5, Sem-7) |

---

### 2.6 `audit_logs`

Security event logging for sensitive operations across the platform.

```sql
CREATE TABLE audit_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT NOT NULL,    -- e.g. LOGIN, PREDICT, EXPORT, ADMIN_ACTION
    user_id     INTEGER,          -- FK → users.id (nullable for anon events)
    description TEXT,             -- Human-readable event description
    ip_address  TEXT,             -- Client IP (if available)
    created_at  TEXT NOT NULL
);
```

Events captured by `log_audit_event()`:
- User login / logout
- ML prediction requests
- PDF dossier exports
- Admin role assignments
- Intervention ticket status changes
- Password changes

---

### 2.7 `model_versions`

Tracks trained model versions and their evaluation metrics for model governance.

```sql
CREATE TABLE model_versions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name     TEXT NOT NULL,          -- e.g. 'final_cgpa_regression'
    version_tag    TEXT,                   -- e.g. 'v2.0.0'
    r2_score       REAL,
    mae            REAL,
    rmse           REAL,
    roc_auc        REAL,
    f1_score       REAL,
    trained_at     TEXT NOT NULL,
    notes          TEXT                    -- Free-text release notes
);
```

---

### 2.8 `dim_academic_calendar`

Kimball Star Schema calendar dimension table enabling time-series analytics.

```sql
CREATE TABLE dim_academic_calendar (
    date_key        INTEGER PRIMARY KEY,   -- YYYYMMDD integer key
    full_date       TEXT NOT NULL,         -- ISO-8601 date string
    year            INTEGER,
    semester        INTEGER,               -- 1 (Jan–Jun) or 2 (Jul–Dec)
    semester_week   INTEGER,               -- Week number within semester (0–24)
    month           INTEGER,
    month_name      TEXT,
    day_of_week     INTEGER,               -- 0=Monday … 6=Sunday
    is_weekend      INTEGER,               -- 1 = weekend
    academic_year   TEXT                   -- e.g. '2025-26'
);
```

---

## 3. Star Schema Analytics Views (Kimball-Style)

All views are designed for direct connection to Power BI or any BI tool.

---

### 3.1 `v_powerbi_prediction_logs` — Fact Table View

Exposes `prediction_logs` with calendar dimension keys for time intelligence.

```sql
CREATE VIEW v_powerbi_prediction_logs AS
SELECT
    pl.id                          AS prediction_id,
    pl.student_name,
    pl.predicted_cgpa,
    pl.risk_flag,
    pl.risk_prob,
    pl.created_at,
    CAST(REPLACE(SUBSTR(pl.created_at, 1, 10), '-', '') AS INTEGER)
                                   AS date_key    -- FK → dim_academic_calendar
FROM prediction_logs pl;
```

---

### 3.2 `v_powerbi_intervention_kpis` — KPI Summary View

Pre-aggregated KPIs for executive dashboards.

```sql
CREATE VIEW v_powerbi_intervention_kpis AS
SELECT
    COUNT(*)                                          AS total_flagged,
    SUM(CASE WHEN status = 'Alert Dispatched'
             THEN 1 ELSE 0 END)                       AS alerts_dispatched,
    SUM(CASE WHEN status = 'Advisor Meeting Scheduled'
             THEN 1 ELSE 0 END)                       AS meetings_scheduled,
    SUM(CASE WHEN status = 'Follow-Up Recorded'
             THEN 1 ELSE 0 END)                       AS resolved,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Follow-Up Recorded'
                         THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0), 2
    )                                                 AS resolution_rate_pct
FROM intervention_tickets;
```

---

### 3.3 `v_powerbi_academic_facts` — Academic Fact View

Joins prediction events with calendar dimension for full time-intelligence support.

```sql
CREATE VIEW v_powerbi_academic_facts AS
SELECT
    pl.id            AS fact_id,
    pl.student_name,
    pl.predicted_cgpa,
    pl.risk_flag,
    pl.risk_prob,
    cal.year,
    cal.semester,
    cal.semester_week,
    cal.academic_year,
    pl.created_at
FROM prediction_logs pl
LEFT JOIN dim_academic_calendar cal
    ON CAST(REPLACE(SUBSTR(pl.created_at, 1, 10), '-', '') AS INTEGER) = cal.date_key;
```

---

### 3.4 `v_powerbi_student_dim` — Student Dimension View

Student dimension for star schema joins.

```sql
CREATE VIEW v_powerbi_student_dim AS
SELECT DISTINCT
    student_name     AS student_key,
    student_name     AS display_name,
    MIN(created_at)  AS first_seen,
    MAX(created_at)  AS last_seen,
    COUNT(*)         AS total_predictions
FROM prediction_logs
GROUP BY student_name;
```

---

### 3.5 `v_powerbi_major_aggregates` — Major-Level Aggregates

Aggregated performance metrics grouped by academic major.

```sql
CREATE VIEW v_powerbi_major_aggregates AS
SELECT
    JSON_EXTRACT(features_json, '$.Major')      AS major,
    COUNT(*)                                    AS student_count,
    ROUND(AVG(predicted_cgpa), 3)               AS avg_predicted_cgpa,
    ROUND(AVG(risk_prob), 3)                    AS avg_risk_prob,
    SUM(risk_flag)                              AS total_at_risk,
    ROUND(100.0 * SUM(risk_flag) / COUNT(*), 2) AS risk_rate_pct
FROM prediction_logs
WHERE features_json IS NOT NULL
GROUP BY JSON_EXTRACT(features_json, '$.Major');
```

---

## 4. Computed Velocity Metrics

These metrics are computed at query time from `student_checkpoints`:

### Attendance Velocity

```
AttVelocity = (MAX(attendance_pct) over latest checkpoint
               - MIN(attendance_pct) over earliest checkpoint)
              / (latest semester_week - earliest semester_week)
```

### CGPA Velocity

```
CGPAVelocity = (latest predicted_cgpa - earliest predicted_cgpa)
               / (latest semester_week - earliest semester_week)
```

**Interpretation:**

| Velocity | Meaning |
|---|---|
| Positive | Improving trend |
| Zero | Stable / no change |
| Negative | Deteriorating — consider triggering intervention |

---

## 5. Migration Files

Database migrations live in the `sql/` directory:

| File | Purpose |
|---|---|
| `sql/001_init.sql` | Base tables — users, prediction_logs |
| `sql/002_checkpoints.sql` | student_checkpoints table |
| `sql/003_interventions.sql` | intervention_tickets table |
| `sql/004_audit.sql` | audit_logs, subject_performance |
| `sql/005_v2_schema_extensions.sql` | v2.0 additions — model_versions, dim_academic_calendar, all Power BI views |

### `sql/005_v2_schema_extensions.sql` (key additions)

```sql
-- PostgreSQL-compatible version
CREATE TABLE IF NOT EXISTS model_versions (
    id          SERIAL PRIMARY KEY,
    model_name  TEXT NOT NULL,
    version_tag TEXT,
    r2_score    DOUBLE PRECISION,
    mae         DOUBLE PRECISION,
    rmse        DOUBLE PRECISION,
    roc_auc     DOUBLE PRECISION,
    f1_score    DOUBLE PRECISION,
    trained_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS dim_academic_calendar (
    date_key      INTEGER PRIMARY KEY,
    full_date     DATE NOT NULL,
    year          INTEGER,
    semester      INTEGER,
    semester_week INTEGER,
    month         INTEGER,
    month_name    TEXT,
    day_of_week   INTEGER,
    is_weekend    BOOLEAN,
    academic_year TEXT
);

-- Views as above (PostgreSQL syntax)
```

---

*Document version: 2.0 | Last updated: 2026-11*
