# Feature Gap Analysis (`FEATURE_GAP_ANALYSIS.md`)

| Domain | Current State | Target State (EduPredict AI 2.0) | Priority |
|---|---|---|---|
| **Regression ML** | Gradient Boosting only (`MAE 0.0987` CV), point estimate only | Multi-model comparison (Linear, Ridge, Lasso, RF, GB, SVR) + Conformal prediction intervals (`90%` coverage) + Residual diagnostics | **P0** |
| **Risk Intelligence** | Uncalibrated Logistic Regression, binary `at_risk`/`not_at_risk`, no PR-AUC/F2 | Calibrated (Platt/Isotonic) classifiers (LR, RF, GB) + `PR-AUC`, `F2`, `Brier`, `ECE` + 4-tier risk (`Critical`, `High`, `Moderate`, `Low`) | **P0** |
| **Cold-Start Support** | Requires `Previous_CGPA`; fails for 1st-semester students | Dual-model ablation: Full Model + Behavioral Cold-Start Model (without `Previous_CGPA`) | **P0** |
| **Explainable AI** | Marginal baseline perturbation only | Model-grounded local feature attribution, counterfactual minimum-viable-action optimizer (`scipy.optimize`), + "Academic Twin" KNN peer matching | **P0** |
| **Unsupervised ML** | None | K-Means clustering + Elbow & Silhouette selection + PCA 2D projection + empirical cluster profiles | **P1** |
| **Fairness & Drift** | None | Subgroup Fairness Audit (`Gender`, `Major` parity & equal opportunity) + PSI Data Drift detector on batch CSVs | **P1** |
| **Database & Workflows** | No longitudinal checkpoints or intervention tickets | `student_checkpoints`, `intervention_tickets`, `subject_performance`, `model_versions`, `audit_logs`, `v_powerbi_intervention_kpis` | **P0** |
| **AI Counselor** | Static rule-based guidance only | Configurable LLM (Gemini API via env var) + strict ML-context grounding + deterministic fallback when offline | **P1** |
| **Adaptive Study Planner** | Static Pomodoro distribution | Task completion tracking, missed-task rescheduling, subject prioritization, planned vs completed hours | **P1** |
| **Subject Analytics** | Overall CGPA only | Subject-level marks, internal assessments, attendance, weak-subject detection & recommendations | **P1** |
| **Role Dashboards & RBAC** | Public endpoints + basic login modal | Student, Faculty, and Admin RBAC enforcement (`require_advisor_role`, `require_admin_role`) + Admin user/model/audit views | **P1** |
| **Data Quality & PDF** | Basic CSV schema check; client-side `window.print()` | Full CSV data quality report (missing, duplicates, outliers, leakage) + Server-side PDF Dossier (`fpdf2`) | **P1** |
| **MLOps & CI/CD** | Basic `unittest` CI | Experiment tracking registry (`mlflow` optional/JSON artifact registry), drift checks, expanded unit + integration tests | **P2** |
