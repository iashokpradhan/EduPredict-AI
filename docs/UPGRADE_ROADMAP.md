# EduPredict AI 2.0 — Prioritized Upgrade Roadmap (`UPGRADE_ROADMAP.md`)

## Execution Stages

1. **Stage 1 — Audit & Documentation (Current):** Complete repository audit, architecture baseline, gap analysis, and technical decisions.
2. **Stage 2 — Bug Fixes & Baseline Stabilization:** Fix the `innerHTML` regression in `frontend/index.html`, verify all 66 baseline tests pass `100%`.
3. **Stage 3 — Database & Kimball Star Schema Upgrades:** Add `student_checkpoints`, `intervention_tickets`, `subject_performance`, `model_versions`, and `audit_logs` tables + `v_powerbi_intervention_kpis` view (dual SQLite/PostgreSQL).
4. **Stage 4 — Core ML, Cold-Start, Conformal Intervals & Risk Calibration:** Upgrade training pipeline with multi-model regression & classification comparison, 5-fold CV (`mean ± std`), `PR-AUC`, `F2`, Brier/ECE, conformal intervals, and Behavioral Cold-Start models.
5. **Stage 5 — Hybrid Recommender (Academic Twins + Counterfactual), Fairness & PSI Drift:** Implement KNN Academic Twin matching, `scipy.optimize` constrained counterfactual optimizer, Gender/Major fairness audit, and 10-decile PSI drift detector.
6. **Stage 6 — Unsupervised Clustering (K-Means + PCA) & Data Quality Engine:** Implement student segmentation (Elbow/Silhouette/PCA) and comprehensive CSV Data Quality Profiler.
7. **Stage 7 — AI Academic Counselor, Adaptive Study Planner & Subject Analytics:** Build Gemini-compatible AI Counselor with safe deterministic fallback, adaptive completion-aware study planner, and subject-wise performance module.
8. **Stage 8 — FastAPI Endpoints, RBAC, Admin Controls & Server-Side PDF Dossier:** Expose all new `/api/v1/*` and backward-compatible endpoints, enforce RBAC on protected faculty/admin routes, and add `fpdf2` PDF dossier generation.
9. **Stage 9 — Frontend UI/UX Upgrades (Navy/Cream/Coral):** Integrate Cold-Start toggle, Academic Twins, Counterfactual Auto-Optimizer, SVG Checkpoint Trajectory chart, Live Power BI Slicers, Advisor Intervention Pipeline, PSI Drift banner, K-Means & Fairness diagnostics, AI Counselor chat, Subject Analytics, and Admin Overview.
10. **Stage 10 — Automated Testing, Comprehensive Docs & Deployment Verification:** Add full `tests/unit/test_v2_features.py` coverage, run full `unittest` suite, update `docs/*` and `README.md`, and verify live FastAPI server + endpoints.
