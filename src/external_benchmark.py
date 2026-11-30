"""Optional benchmark on a REAL public dataset: UCI "Student Performance".

Cortez, P. & Silva, A. (2008). Using data mining to predict secondary school
student performance. (Portuguese secondary schools, grades on a 0-20 scale.)

Download ``student-mat.csv`` and/or ``student-por.csv`` from the UCI repository
into ``data/external/`` and run::

    python -m src.external_benchmark

Results are written to ``models/external_benchmark.json`` and shown in the
Diagnostics tab. Nothing is displayed unless this script has actually run.
The populations, scales and features differ from the IILM model, so the numbers
are a sanity check on the *method*, not a head-to-head comparison.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FILES = ["student-mat.csv", "student-por.csv"]
BEHAVIOURAL = ["studytime", "failures", "absences", "freetime", "goout", "Dalc", "Walc", "health",
               "traveltime", "famrel", "age", "sex", "address", "schoolsup", "famsup", "paid",
               "activities", "higher", "internet", "romantic"]


def _pipeline(model, frame: pd.DataFrame) -> Pipeline:
    num = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    cat = [c for c in frame.columns if c not in num]
    pre = ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def _cv_mae(frame: pd.DataFrame, y: pd.Series, model) -> float:
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    return float(mean_absolute_error(y, cross_val_predict(_pipeline(model, frame), frame, y, cv=cv)))


def run(data_dir: Path | None = None, out_path: Path | None = None) -> dict:
    data_dir = data_dir or ROOT / "data" / "external"
    out_path = out_path or ROOT / "models" / "external_benchmark.json"
    results = []
    for name in FILES:
        path = data_dir / name
        if not path.is_file():
            continue
        df = pd.read_csv(path, sep=";")
        y = df["G3"].astype(float)
        early = df[[c for c in BEHAVIOURAL if c in df.columns]]
        with_prior = df[[c for c in BEHAVIOURAL if c in df.columns] + ["G1", "G2"]]
        results.append({
            "file": name, "n": int(len(df)), "scale": "0-20 grade points",
            "cv_mae": {
                "mean_baseline": round(float(mean_absolute_error(y, np.full(len(y), y.mean()))), 3),
                "previous_grade_baseline_G3_equals_G2": round(float(mean_absolute_error(y, df["G2"])), 3),
                "ridge_without_prior_grades": round(_cv_mae(early, y, Ridge()), 3),
                "gradient_boosting_without_prior_grades": round(_cv_mae(early, y, GradientBoostingRegressor(random_state=42)), 3),
                "ridge_with_G1_G2": round(_cv_mae(with_prior, y, Ridge()), 3),
                "gradient_boosting_with_G1_G2": round(_cv_mae(with_prior, y, GradientBoostingRegressor(random_state=42)), 3),
            },
            "protocol": "5-fold cross-validated MAE, seed 42",
        })
    if not results:
        report = {"status": "not_run", "message": f"No UCI files found in {data_dir}. See module docstring."}
    else:
        report = {
            "status": "evaluated",
            "dataset": "UCI Machine Learning Repository: Student Performance",
            "citation": "Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance.",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results": results,
            "interpretation": ("Prior grades (G1/G2) dominate prediction, mirroring the Previous_CGPA finding. "
                               "Different population, scale and features: a method sanity check, not a direct comparison."),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
