-- =====================================================================
-- EduPredict AI 2.0 — Longitudinal, Intervention, Subject & Governance Schema
-- Compatible with PostgreSQL 14+
-- =====================================================================

-- 1. Longitudinal Student Checkpoints (Week 0, 4, 8, 12)
CREATE TABLE IF NOT EXISTS student_checkpoints (
    id SERIAL PRIMARY KEY,
    student_ref VARCHAR(64) NOT NULL,
    student_name VARCHAR(120) NOT NULL,
    major VARCHAR(100) NOT NULL,
    semester_week INTEGER NOT NULL CHECK (semester_week IN (0, 4, 8, 12)),
    attendance_pct NUMERIC(5,2) NOT NULL CHECK (attendance_pct >= 0 AND attendance_pct <= 100),
    study_hours_per_day NUMERIC(4,2) NOT NULL CHECK (study_hours_per_day >= 0 AND study_hours_per_day <= 24),
    sleep_hours NUMERIC(4,2) NOT NULL CHECK (sleep_hours >= 0 AND sleep_hours <= 24),
    social_hours_week NUMERIC(5,2) NOT NULL CHECK (social_hours_week >= 0 AND social_hours_week <= 168),
    sessional_score_pct NUMERIC(5,2),
    prev_cgpa NUMERIC(4,2) NOT NULL CHECK (prev_cgpa >= 0 AND prev_cgpa <= 4),
    predicted_cgpa NUMERIC(4,2) NOT NULL,
    risk_prob NUMERIC(5,4) NOT NULL,
    recorded_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_student_ref ON student_checkpoints(student_ref);
CREATE INDEX IF NOT EXISTS idx_checkpoints_week ON student_checkpoints(semester_week);

-- 2. Closed-Loop Advisor Intervention Tickets
CREATE TABLE IF NOT EXISTS intervention_tickets (
    id SERIAL PRIMARY KEY,
    ticket_code VARCHAR(32) UNIQUE NOT NULL,
    student_name VARCHAR(120) NOT NULL,
    recipient_email VARCHAR(160) NOT NULL,
    major VARCHAR(100) NOT NULL,
    predicted_cgpa NUMERIC(4,2) NOT NULL,
    risk_prob NUMERIC(5,4) NOT NULL,
    status VARCHAR(40) NOT NULL CHECK (status IN (
        'Flagged',
        'Alert Dispatched',
        'Advisor Meeting Scheduled',
        'Follow-Up Recorded'
    )),
    recommended_action TEXT NOT NULL,
    advisor_notes TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_interventions_status ON intervention_tickets(status);

-- 3. Subject-Wise Performance Analytics
CREATE TABLE IF NOT EXISTS subject_performance (
    id SERIAL PRIMARY KEY,
    student_ref VARCHAR(64) NOT NULL,
    subject_code VARCHAR(24) NOT NULL,
    subject_name VARCHAR(120) NOT NULL,
    major VARCHAR(100) NOT NULL,
    internal_marks NUMERIC(5,2) NOT NULL CHECK (internal_marks >= 0 AND internal_marks <= 100),
    assignment_score NUMERIC(5,2) NOT NULL CHECK (assignment_score >= 0 AND assignment_score <= 100),
    attendance_pct NUMERIC(5,2) NOT NULL CHECK (attendance_pct >= 0 AND attendance_pct <= 100),
    study_hours_week NUMERIC(4,2) NOT NULL CHECK (study_hours_week >= 0 AND study_hours_week <= 80),
    previous_exam_score NUMERIC(5,2) NOT NULL CHECK (previous_exam_score >= 0 AND previous_exam_score <= 100),
    recorded_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_subject_perf_ref ON subject_performance(student_ref);

-- 4. Model Versions Registry
CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    version VARCHAR(40) NOT NULL,
    mae NUMERIC(6,4),
    rmse NUMERIC(6,4),
    r2 NUMERIC(6,4),
    roc_auc NUMERIC(6,4),
    pr_auc NUMERIC(6,4),
    f2_score NUMERIC(6,4),
    brier_score NUMERIC(6,4),
    ece NUMERIC(6,4),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Security & Governance Audit Logs
CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    actor_email VARCHAR(160) NOT NULL,
    actor_role VARCHAR(32) NOT NULL,
    action VARCHAR(100) NOT NULL,
    resource VARCHAR(120) NOT NULL,
    details_json TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 6. Academic Calendar Dimension (Kimball Star Schema)
CREATE TABLE IF NOT EXISTS dim_academic_calendar (
    calendar_key VARCHAR(20) PRIMARY KEY,
    academic_year VARCHAR(16) NOT NULL,
    semester_name VARCHAR(32) NOT NULL,
    semester_number INTEGER NOT NULL
);

-- 7. Power BI Views (Prediction Logs Alias + Intervention KPIs)
CREATE VIEW IF NOT EXISTS v_powerbi_prediction_logs AS
SELECT
    prediction_id,
    student_id,
    major,
    gender,
    attendance_pct,
    study_hours_per_day,
    previous_cgpa,
    predicted_cgpa,
    risk_probability,
    risk_label,
    created_at AS prediction_timestamp
FROM predictions;

CREATE VIEW IF NOT EXISTS v_powerbi_intervention_kpis AS
SELECT
    COUNT(*) AS total_tickets,
    SUM(CASE WHEN status = 'Flagged' THEN 1 ELSE 0 END) AS flagged_count,
    SUM(CASE WHEN status = 'Alert Dispatched' THEN 1 ELSE 0 END) AS alerts_dispatched_count,
    SUM(CASE WHEN status = 'Advisor Meeting Scheduled' THEN 1 ELSE 0 END) AS meetings_scheduled_count,
    SUM(CASE WHEN status = 'Follow-Up Recorded' THEN 1 ELSE 0 END) AS follow_up_recorded_count,
    CASE
        WHEN COUNT(*) = 0 THEN 0.0
        ELSE ROUND(SUM(CASE WHEN status = 'Follow-Up Recorded' THEN 1.0 ELSE 0.0 END) / COUNT(*) * 100, 2)
    END AS resolution_rate_pct
FROM intervention_tickets;
