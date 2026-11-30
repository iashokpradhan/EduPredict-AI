"""AI Academic Counselor for EduPredict AI 2.0.

Architecture:
- The ML models compute all numerical forecasts and probabilities.
- The AI Counselor explains, summarizes, and generates personalized guidance
  using ONLY the structured ML context (never inventing metrics).
- Supports Gemini API via GEMINI_API_KEY environment variable, with a clean
  deterministic fallback when offline or unconfigured.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


def _build_structured_fallback(
    question: str,
    student_features: dict[str, Any],
    prediction: dict[str, Any] | None,
    risk: dict[str, Any] | None,
    attributions: list[dict[str, Any]] | None,
) -> str:
    q = question.strip().lower()
    major = student_features.get("Major", "your major")
    att = float(student_features.get("Attendance_Pct", 0))
    study = float(student_features.get("Study_Hours_Per_Day", 0))
    sleep = float(student_features.get("Sleep_Hours", 7))
    prev = float(student_features.get("Previous_CGPA", 0))

    pred_cgpa = prediction.get("predicted_cgpa") if prediction else None
    risk_prob = risk.get("risk_probability") if risk else None
    risk_tier = risk.get("risk_tier", "Normal") if risk else "Normal"

    lines: list[str] = []
    if pred_cgpa is not None:
        lines.append(
            f"Based on your {major} profile, the ML model forecasts a Final CGPA of {float(pred_cgpa):.2f} "
            f"(Risk Tier: {risk_tier}, probability {float(risk_prob or 0)*100:.1f}%)."
        )

    if attributions:
        top_neg = [a for a in attributions if a.get("point_contribution", 0) < 0]
        top_pos = [a for a in attributions if a.get("point_contribution", 0) > 0]
        if top_neg and ("why" in q or "low" in q or "factor" in q or "influence" in q or "risk" in q):
            drags = ", ".join(f"{a['friendly_name']} ({a['point_contribution']:+.2f})" for a in top_neg[:2])
            lines.append(f"Primary downward drivers relative to the cohort baseline: {drags}.")
        if top_pos:
            boosts = ", ".join(f"{a['friendly_name']} ({a['point_contribution']:+.2f})" for a in top_pos[:2])
            lines.append(f"Positive strengths supporting your score: {boosts}.")

    if "30-day" in q or "plan" in q or "improve" in q:
        target_att = min(100.0, max(85.0, att + 10.0))
        target_study = min(8.0, max(4.0, study + 1.5))
        lines.append(
            f"30-Day Action Focus: 1) Raise attendance from {att:.1f}% toward {target_att:.0f}%. "
            f"2) Build daily independent study from {study:.1f} hrs to {target_study:.1f} hrs using 25-min Pomodoro blocks. "
            f"3) Protect >= 7.0 hrs nightly sleep (currently {sleep:.1f} hrs) to avoid burnout."
        )
    else:
        if att < 80:
            lines.append(f"Immediate priority: Your attendance ({att:.1f}%) is below 80%; attending every remaining lecture yields the fastest risk reduction.")
        if study < 3.5:
            lines.append(f"Study habit note: Adding +1.5 hrs/day of active problem practice above your current {study:.1f} hrs/day will meaningfully strengthen outcomes.")
        if prev < 2.5:
            lines.append(f"Foundation note: With a Prior CGPA of {prev:.2f}, pairing weekly faculty office hours with peer review is strongly recommended.")

    if not lines:
        lines.append(
            f"Your current {major} habits ({att:.1f}% attendance, {study:.1f} hrs/day study, {sleep:.1f} hrs sleep) "
            "are on record. Ask about your risk factors, a 30-day plan, or target CGPA strategy."
        )
    return "\n\n".join(lines)


async def generate_counselor_reply(
    question: str,
    student_features: dict[str, Any],
    prediction: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    attributions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Answer student/advisor questions grounded strictly in ML outputs."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    fallback_text = _build_structured_fallback(question, student_features, prediction, risk, attributions)

    if not api_key:
        return {
            "provider": "deterministic_context_counselor",
            "model_grounded": True,
            "reply": fallback_text,
        }

    system_prompt = (
        "You are EduPredict AI Academic Counselor at IILM University. "
        "Explain the provided ML prediction, risk tier, and feature attributions clearly and supportively. "
        "NEVER invent numbers, grades, or metrics not present in the JSON context."
    )
    context_blob = {
        "student_profile": student_features,
        "ml_prediction": prediction,
        "risk_assessment": risk,
        "feature_attributions": attributions[:5] if attributions else [],
        "question": question,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": f"{system_prompt}\n\nContext:\n{context_blob}"}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 400},
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return {"provider": "gemini-2.0-flash", "model_grounded": True, "reply": text.strip()}
    except Exception:
        pass

    return {
        "provider": "deterministic_context_counselor",
        "model_grounded": True,
        "reply": fallback_text,
    }
