"""Hybrid Recommender & Constrained Counterfactual Optimizer for EduPredict AI 2.0.

Provides:
1. "Academic Twin" Collaborative Recommender (KNN over standardized training cohort)
2. Constrained Counterfactual Minimum-Viable-Action Optimizer (scipy.optimize + grid safeguard)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def find_academic_twins(student_features: dict[str, Any], twins_bundle: dict[str, Any] | None) -> dict[str, Any]:
    """Find top 25 nearest historical peers and extract empirical success benchmarks."""
    if not twins_bundle:
        return {
            "available": False,
            "twin_match_count": 0,
            "successful_twin_count": 0,
            "avg_cgpa_gain": 0.0,
            "pct_high_attendance_85_plus": 0.0,
            "median_study_hours": 0.0,
            "empirical_summary": "Academic Twin cohort index is not loaded.",
        }

    feat_names = twins_bundle["feature_names"]
    scaler = twins_bundle["scaler"]
    knn = twins_bundle["knn"]
    cohort: pd.DataFrame = twins_bundle["cohort_records"]

    row = pd.DataFrame([{k: float(student_features.get(k, 0.0)) for k in feat_names}])
    X_scaled = scaler.transform(row)
    _, indices = knn.kneighbors(X_scaled, n_neighbors=min(25, len(cohort)))
    peers = cohort.iloc[indices[0]].copy()

    # Prioritize Major match if enough peers share the same Major
    target_major = str(student_features.get("Major", "")).strip()
    major_peers = peers[peers["Major"] == target_major]
    if len(major_peers) >= 8:
        peers = major_peers

    peers["cgpa_gain"] = peers["Final_CGPA"] - peers["Previous_CGPA"]
    successful = peers[(peers["cgpa_gain"] >= 0.25) | (peers["Final_CGPA"] >= 3.0)]
    if len(successful) == 0:
        successful = peers.sort_values("Final_CGPA", ascending=False).head(5)

    avg_gain = round(float(successful["cgpa_gain"].mean()), 2)
    pct_85 = round(float((successful["Attendance_Pct"] >= 85.0).mean() * 100.0), 1)
    med_study = round(float(successful["Study_Hours_Per_Day"].median()), 1)

    return {
        "available": True,
        "twin_match_count": int(len(peers)),
        "successful_twin_count": int(len(successful)),
        "avg_cgpa_gain": avg_gain,
        "pct_high_attendance_85_plus": pct_85,
        "median_study_hours": med_study,
        "empirical_summary": (
            f"Among {len(successful)} successful historical peers with similar profiles, "
            f"{pct_85}% maintained >=85% attendance with a median {med_study} hrs/day study "
            f"routine (avg gain: {'+' if avg_gain >= 0 else ''}{avg_gain:.2f} CGPA)."
        ),
    }


def optimize_counterfactual(
    student_features: dict[str, Any],
    reg_pipeline: Any,
    risk_pipeline: Any,
    target_cgpa: float = 2.50,
) -> dict[str, Any]:
    """Find minimal realistic behavioral adjustments (Attendance, Study, Sleep) to hit target_cgpa & risk < 0.15."""
    base_att = float(student_features.get("Attendance_Pct", 75.0))
    base_study = float(student_features.get("Study_Hours_Per_Day", 2.0))
    base_sleep = float(student_features.get("Sleep_Hours", 6.5))
    base_social = float(student_features.get("Social_Hours_Week", 10.0))

    max_d_att = max(0.0, 100.0 - base_att)
    max_d_study = max(0.0, 10.0 - base_study)
    min_d_sleep = max(0.0, 7.0 - base_sleep)  # Burnout guard: enforce Sleep_Hours >= 7.0
    max_d_sleep = max(min_d_sleep, 9.0 - base_sleep)

    def _eval(d_att: float, d_study: float, d_sleep: float) -> tuple[float, float]:
        cand = dict(student_features)
        cand["Attendance_Pct"] = min(100.0, base_att + d_att)
        cand["Study_Hours_Per_Day"] = min(10.0, base_study + d_study)
        cand["Sleep_Hours"] = max(7.0, min(9.5, base_sleep + d_sleep))
        cand["Social_Hours_Week"] = max(2.0, base_social)
        df_cand = pd.DataFrame([cand])
        pred_cgpa = float(reg_pipeline.predict(df_cand)[0])
        risk_prob = float(risk_pipeline.predict_proba(df_cand)[0][1]) if risk_pipeline is not None else (0.05 if pred_cgpa >= 2.0 else 0.65)
        return pred_cgpa, risk_prob

    # Continuous optimization via Powell with soft barrier penalty
    def _objective(x: np.ndarray) -> float:
        d_att = float(np.clip(x[0], 0.0, max_d_att))
        d_study = float(np.clip(x[1], 0.0, max_d_study))
        d_sleep = float(np.clip(x[2], min_d_sleep, max_d_sleep))
        pred, r_prob = _eval(d_att, d_study, d_sleep)

        effort = (d_att / 25.0) + (d_study / 3.0) + (abs(d_sleep - min_d_sleep) / 2.0)
        penalty = 0.0
        if pred < target_cgpa:
            penalty += 50.0 * (target_cgpa - pred) ** 2 + 10.0 * (target_cgpa - pred)
        if r_prob >= 0.15:
            penalty += 40.0 * (r_prob - 0.15) ** 2 + 5.0 * (r_prob - 0.15)
        return effort + penalty

    best_d_att, best_d_study, best_d_sleep = 0.0, 0.0, min_d_sleep
    best_pred, best_risk = _eval(best_d_att, best_d_study, best_d_sleep)
    feasible = (best_pred >= target_cgpa) and (best_risk < 0.15)

    if not feasible:
        res = minimize(
            _objective,
            x0=np.array([min(15.0, max_d_att), min(2.0, max_d_study), min_d_sleep]),
            method="Powell",
            options={"maxiter": 120},
        )
        cand_att = float(np.clip(res.x[0], 0.0, max_d_att))
        cand_study = float(np.clip(res.x[1], 0.0, max_d_study))
        cand_sleep = float(np.clip(res.x[2], min_d_sleep, max_d_sleep))
        p_cgpa, p_risk = _eval(cand_att, cand_study, cand_sleep)

        best_d_att, best_d_study, best_d_sleep = cand_att, cand_study, cand_sleep
        best_pred, best_risk = p_cgpa, p_risk
        feasible = (best_pred >= target_cgpa) and (best_risk < 0.15)

        # Grid refinement if Powell stopped shy of feasibility
        if not feasible:
            best_effort = float("inf")
            for da in np.linspace(0.0, max_d_att, 7):
                for ds in np.linspace(0.0, max_d_study, 7):
                    pc, pr = _eval(float(da), float(ds), min_d_sleep)
                    eff = (da / 25.0) + (ds / 3.0)
                    if pc >= target_cgpa and pr < 0.15 and eff < best_effort:
                        best_effort = eff
                        best_d_att, best_d_study, best_d_sleep = float(da), float(ds), min_d_sleep
                        best_pred, best_risk = pc, pr
                        feasible = True
                    elif not feasible and (pc > best_pred):
                        best_d_att, best_d_study, best_d_sleep = float(da), float(ds), min_d_sleep
                        best_pred, best_risk = pc, pr

    best_d_att = round(best_d_att, 1)
    best_d_study = round(best_d_study, 1)
    best_d_sleep = round(best_d_sleep, 1)
    new_att = round(min(100.0, base_att + best_d_att), 1)
    new_study = round(min(10.0, base_study + best_d_study), 1)
    new_sleep = round(max(7.0, min(9.5, base_sleep + best_d_sleep)), 1)

    summary = (
        f"Increase Attendance by +{best_d_att:.1f}% (to {new_att:.1f}%), "
        f"add +{best_d_study:.1f} hrs/day study (to {new_study:.1f} hrs/day), "
        f"and maintain >= {new_sleep:.1f} hrs nightly sleep (burnout guard)."
    )

    return {
        "target_cgpa": round(target_cgpa, 2),
        "feasible": bool(feasible),
        "delta_attendance": best_d_att,
        "delta_study_hours": best_d_study,
        "delta_sleep_hours": best_d_sleep,
        "recommended_attendance_pct": new_att,
        "recommended_study_hours": new_study,
        "recommended_sleep_hours": new_sleep,
        "post_intervention_cgpa": round(best_pred, 2),
        "post_intervention_risk_probability": round(best_risk, 4),
        "wellbeing_guard_active": new_sleep >= 7.0,
        "action_summary": summary,
    }
