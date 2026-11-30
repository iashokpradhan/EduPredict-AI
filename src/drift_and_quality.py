"""Population Stability Index (PSI) Drift Detector & CSV Data Quality Pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_batch_psi(df: pd.DataFrame, psi_baseline: dict[str, Any] | None) -> dict[str, Any]:
    """Compute per-feature PSI and overall drift severity against training quantile deciles."""
    if not psi_baseline:
        return {
            "available": False,
            "overall_status": "Unknown (No Baseline)",
            "max_psi": 0.0,
            "feature_psi_breakdown": {},
            "warning_message": None,
        }

    breakdown: dict[str, dict[str, Any]] = {}
    max_psi = 0.0

    for feat, spec in psi_baseline.items():
        if feat not in df.columns:
            continue
        vals = pd.to_numeric(df[feat], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue

        raw_edges = spec["bin_edges"]
        edges = np.array(
            [(-np.inf if e is None and idx == 0 else (np.inf if e is None else float(e))) for idx, e in enumerate(raw_edges)],
            dtype=float,
        )
        expected = np.clip(np.array(spec["expected_proportions"], dtype=float), 1e-4, 1.0)
        counts, _ = np.histogram(vals, bins=edges)
        actual = np.clip(counts / max(1, len(vals)), 1e-4, 1.0)

        psi_val = float(np.sum((actual - expected) * np.log(actual / expected)))
        psi_val = round(max(0.0, psi_val), 4)
        max_psi = max(max_psi, psi_val)

        if psi_val > 0.25:
            status = "Significant Drift"
        elif psi_val >= 0.10:
            status = "Moderate Shift"
        else:
            status = "Stable"

        breakdown[feat] = {"psi": psi_val, "status": status}

    if max_psi > 0.25:
        overall = "Significant Drift"
        warning = f"PSI Alert (max PSI = {max_psi:.3f} > 0.25): Uploaded cohort differs significantly from training distribution."
    elif max_psi >= 0.10:
        overall = "Moderate Shift"
        warning = f"PSI Notice (max PSI = {max_psi:.3f}): Moderate distribution shift detected in uploaded batch."
    else:
        overall = "Stable"
        warning = None

    return {
        "available": True,
        "overall_status": overall,
        "max_psi": round(max_psi, 4),
        "feature_psi_breakdown": breakdown,
        "warning_message": warning,
    }


def validate_dataset_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Run automated data quality checks (missing values, duplicates, domain bounds, leakage)."""
    total_records = int(len(df))
    duplicate_records = int(df.duplicated().sum())
    missing_values = {str(col): int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    invalid_counts: dict[str, int] = {}
    invalid_mask = pd.Series(False, index=df.index)

    if "Attendance_Pct" in df.columns:
        att = pd.to_numeric(df["Attendance_Pct"], errors="coerce")
        bad_att = att.isna() | (att < 0) | (att > 100)
        if int(bad_att.sum()) > 0:
            invalid_counts["Attendance_Pct"] = int(bad_att.sum())
            invalid_mask |= bad_att

    if "Previous_CGPA" in df.columns:
        cgpa = pd.to_numeric(df["Previous_CGPA"], errors="coerce")
        bad_cgpa = cgpa.isna() | (cgpa < 0) | (cgpa > 4.0)
        if int(bad_cgpa.sum()) > 0:
            invalid_counts["Previous_CGPA"] = int(bad_cgpa.sum())
            invalid_mask |= bad_cgpa

    if "Study_Hours_Per_Day" in df.columns:
        sh = pd.to_numeric(df["Study_Hours_Per_Day"], errors="coerce")
        bad_sh = sh.isna() | (sh < 0) | (sh > 24.0)
        if int(bad_sh.sum()) > 0:
            invalid_counts["Study_Hours_Per_Day"] = int(bad_sh.sum())
            invalid_mask |= sh.isna() | (sh < 0) | (sh > 24.0)

    rejected_records = int(invalid_mask.sum())
    valid_records = max(0, total_records - rejected_records)

    warnings: list[str] = []
    if "Final_CGPA" in df.columns:
        warnings.append("Target Leakage Warning: 'Final_CGPA' column present; excluded automatically from inference.")
    if duplicate_records > 0:
        warnings.append(f"Detected {duplicate_records} duplicate row(s) in uploaded dataset.")
    if rejected_records > 0:
        warnings.append(f"{rejected_records} row(s) failed domain validation and were flagged.")

    return {
        "total_records": total_records,
        "valid_records": valid_records,
        "rejected_records": rejected_records,
        "missing_values": missing_values,
        "duplicate_records": duplicate_records,
        "invalid_values": invalid_counts,
        "warnings": warnings,
    }
