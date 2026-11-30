"""Input guardrails: out-of-distribution warnings and consistency checks.

A model is only trustworthy near the data it was trained on. These helpers flag
inputs outside the observed training range (or with unseen categories) so the
UI can tell the user the estimate is an extrapolation.
"""

from __future__ import annotations

from typing import Any


def ood_warnings(features: dict[str, Any], metadata: dict[str, Any] | None) -> list[dict[str, str]]:
    """Return human-readable warnings; empty list means the input looks in-distribution."""
    if not metadata:
        return []
    warnings: list[dict[str, str]] = []
    for name, bounds in (metadata.get("feature_ranges") or {}).items():
        value = features.get(name)
        if value is None:
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        if value < lo or value > hi:
            warnings.append({
                "feature": name,
                "kind": "out_of_range",
                "message": f"{name}={value:g} is outside the range seen in training ({lo:g}-{hi:g}); "
                           "the estimate is an extrapolation and less reliable.",
            })
    for name, known in (metadata.get("known_categories") or {}).items():
        value = features.get(name)
        if value is not None and str(value) not in known:
            warnings.append({
                "feature": name,
                "kind": "unseen_category",
                "message": f"{name}='{value}' was not present in training data; "
                           "the model ignores it and uses the average effect instead.",
            })
    return warnings


def consistency_warnings(features: dict[str, Any]) -> list[dict[str, str]]:
    """Cheap plausibility checks that catch data-entry mistakes."""
    out: list[dict[str, str]] = []
    daily = float(features.get("Study_Hours_Per_Day", 0)) + float(features.get("Sleep_Hours", 0))
    social_daily = float(features.get("Social_Hours_Week", 0)) / 7
    if daily + social_daily > 24:
        out.append({"feature": "time_budget", "kind": "inconsistent",
                    "message": "Study + sleep + social hours exceed 24 hours per day; please re-check the inputs."})
    return out
