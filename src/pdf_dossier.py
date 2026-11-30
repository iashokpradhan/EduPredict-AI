"""Server-Side Institutional PDF Dossier Generator using fpdf2."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _safe_ascii(text: Any) -> str:
    """Sanitize strings for built-in PDF Helvetica encoding."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _write_line(pdf: FPDF, text: str, h: float = 6) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, h, _safe_ascii(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _write_para(pdf: FPDF, text: str, h: float = 6) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, h, _safe_ascii(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def generate_academic_dossier_pdf(payload: dict[str, Any]) -> bytes:
    """Render an IILM University EduPredict AI 2.0 Academic Dossier PDF as bytes."""
    pdf = FPDF()
    pdf.set_left_margin(14)
    pdf.set_right_margin(14)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner (Navy #14213D)
    pdf.set_fill_color(20, 33, 61)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(244, 237, 224)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(14, 8)
    pdf.cell(pdf.epw, 8, "IILM UNIVERSITY - EDUPREDICT AI 2.0", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(255, 107, 91)
    pdf.set_x(14)
    pdf.cell(pdf.epw, 6, "Official Academic Forecast, Risk & Early Intervention Dossier", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_y(38)
    pdf.set_text_color(20, 33, 61)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    student_name = payload.get("student_name") or "IILM Student Assessment"
    features = payload.get("features") or {}

    # Section 1: Student Profile
    pdf.set_font("Helvetica", "B", 12)
    _write_line(pdf, f"1. Student Profile: {student_name}  ({timestamp})", h=8)
    pdf.set_font("Helvetica", "", 10)
    profile_line = (
        f"Major: {features.get('Major', 'N/A')} | Gender: {features.get('Gender', 'N/A')} | "
        f"Age: {features.get('Age', 'N/A')} | Prior CGPA: {features.get('Previous_CGPA', 'N/A')}"
    )
    habits_line = (
        f"Attendance: {features.get('Attendance_Pct', 'N/A')}% | Daily Study: {features.get('Study_Hours_Per_Day', 'N/A')} hrs | "
        f"Sleep: {features.get('Sleep_Hours', 'N/A')} hrs | Social: {features.get('Social_Hours_Week', 'N/A')} hrs/wk"
    )
    _write_line(pdf, profile_line)
    _write_line(pdf, habits_line)
    pdf.ln(3)

    # Section 2: Dual-Model Forecast & Risk
    pred = payload.get("prediction") or {}
    risk = payload.get("risk") or {}
    pdf.set_font("Helvetica", "B", 12)
    _write_line(pdf, "2. Dual-Model CGPA Forecast & Calibrated Risk Assessment", h=8)
    pdf.set_font("Helvetica", "", 10)
    pred_cgpa = pred.get("predicted_cgpa", "N/A")
    ci = pred.get("prediction_interval_90") or pred.get("prediction_interval_95") or ["N/A", "N/A"]
    cold_cgpa = pred.get("cold_start_comparison_cgpa", "N/A")
    risk_prob = risk.get("risk_probability")
    risk_pct = f"{float(risk_prob) * 100:.1f}%" if risk_prob is not None else "N/A"
    risk_tier = risk.get("risk_tier", risk.get("label", "N/A"))

    _write_line(pdf, f"Predicted Final CGPA: {pred_cgpa}  (90% Conformal Interval: [{ci[0]}, {ci[1]}])")
    _write_line(pdf, f"Behavioral Cold-Start Estimate (No Prior CGPA): {cold_cgpa}")
    _write_line(pdf, f"Calibrated Academic Risk Probability: {risk_pct}  |  Tier: {risk_tier}")
    pdf.ln(3)

    # Section 3: Top Feature Attributions
    attributions = payload.get("attributions") or []
    pdf.set_font("Helvetica", "B", 12)
    _write_line(pdf, "3. Explainable AI - Top Feature Attributions (vs. Cohort Mean)", h=8)
    pdf.set_font("Helvetica", "", 10)
    if attributions:
        for item in attributions[:5]:
            pts = item.get("point_contribution", 0)
            sign = "+" if float(pts) >= 0 else ""
            _write_para(pdf, f"- {item.get('friendly_name', item.get('feature'))}: {sign}{pts} CGPA pts ({item.get('narrative', '')})")
    else:
        _write_line(pdf, "- Feature attributions unavailable.")
    pdf.ln(3)

    # Section 4: Academic Twins & Counterfactual Recovery
    twins = payload.get("academic_twins") or {}
    cf = payload.get("counterfactual") or {}
    pdf.set_font("Helvetica", "B", 12)
    _write_line(pdf, "4. Academic Twin Cohort Benchmarks & Minimum Recovery Targets", h=8)
    pdf.set_font("Helvetica", "", 10)
    if twins.get("available"):
        _write_para(pdf, f"Peer Cohort Insight: {twins.get('empirical_summary', '')}")
    if cf:
        _write_para(pdf, f"Counterfactual Minimum-Viable Action: {cf.get('action_summary', '')} (Projected Post-Intervention CGPA: {cf.get('post_intervention_cgpa', 'N/A')})")
    pdf.ln(3)

    # Section 5: 4-Week Curriculum Recovery Roadmap
    roadmap = payload.get("roadmap") or []
    pdf.set_font("Helvetica", "B", 12)
    _write_line(pdf, "5. Personalized 4-Week Academic Recovery Roadmap", h=8)
    pdf.set_font("Helvetica", "", 10)
    if roadmap:
        for w in roadmap[:4]:
            _write_para(pdf, f"Week {w.get('week')}: {w.get('theme')} - {w.get('primary_milestone')}")
    else:
        _write_line(pdf, "- Maintain consistent attendance and weekly advisor check-ins.")

    # Ethical Footer
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 110, 125)
    _write_para(pdf, "Ethical Notice: Predictions and risk scores are statistical decision-support estimates for academic advisors and students. They do not constitute official university disciplinary determinations.", h=5)

    return bytes(pdf.output())
