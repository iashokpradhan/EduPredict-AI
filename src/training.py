"""Unified training + evaluation pipeline for EduPredict AI.

One entry point (:func:`train_all`) trains both models, evaluates them on data
that was never used for fitting or calibration, and writes:

* ``models/final_cgpa_regression.joblib``       - regression bundle
* ``models/experimental_risk_classifier.joblib`` - calibrated risk bundle
* ``models/evaluation_report.json``              - every number the UI shows

Nothing displayed by the dashboard is hand-typed: diagnostics, calibration,
fairness and feature-importance figures all come from the report above.

Data split (stratified on the risk label, seed 42)::

    60 % train        -> model fitting + 5-fold CV model selection
    20 % calibration  -> split-conformal interval, probability calibration,
                         decision-threshold selection
    20 % test         -> all reported metrics (touched exactly once)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
RISK_THRESHOLD = 2.0
TARGET = "Final_CGPA"
IDENTIFIER = "Student_ID"
# Protected attribute: accepted by the API for auditing but NOT used for prediction.
EXCLUDED_FROM_MODEL = ["Gender"]
CONFORMAL_ALPHA = 0.05
TARGET_RECALL = 0.85
REPORT_NAME = "evaluation_report.json"
SCHEMA_VERSION = 2


# ── helpers ──────────────────────────────────────────────────────────────────

def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("scale", StandardScaler())]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ],
        remainder="drop",  # columns not listed (e.g. Gender) never reach the model
    )


def _pipeline(estimator: Any, numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline([("preprocessor", _preprocessor(numeric, categorical)), ("model", estimator)])


def _r(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval for a proportion (honest CI when positives are rare)."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [_r(max(0.0, centre - half)), _r(min(1.0, centre + half))]


def conformal_quantile(abs_residuals: np.ndarray, alpha: float = CONFORMAL_ALPHA) -> float:
    """Split-conformal quantile with the finite-sample (n+1) correction."""
    n = len(abs_residuals)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(abs_residuals, level, method="higher"))


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if not mask.any():
            continue
        conf, freq = float(prob[mask].mean()), float(y_true[mask].mean())
        ece += mask.mean() * abs(conf - freq)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(mask.sum()),
                      "mean_predicted": _r(conf), "observed_frequency": _r(freq)})
    return float(ece), table


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000) -> list[float]:
    rng = np.random.default_rng(RANDOM_STATE)
    stats = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return [_r(np.percentile(stats, 2.5)), _r(np.percentile(stats, 97.5))]


# ── regression ───────────────────────────────────────────────────────────────

class _PreviousCgpaBaseline:
    """Naive domain baseline y_hat = Previous_CGPA (evaluation only, never deployed)."""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["Previous_CGPA"].to_numpy(dtype=float)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": _r(mean_absolute_error(y_true, y_pred)),
        "rmse": _r(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": _r(r2_score(y_true, y_pred)),
    }


def _train_regression(X_tr, y_tr, X_cal, y_cal, X_te, y_te, numeric, categorical):
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    for name, est in candidates.items():
        pipe = _pipeline(est, numeric, categorical)
        cv_mae = -cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="neg_mean_absolute_error")
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        rows.append({
            "model": name,
            "cv_mae_mean": _r(cv_mae.mean()), "cv_mae_std": _r(cv_mae.std()),
            **{f"test_{k}": v for k, v in _regression_metrics(y_te, pipe.predict(X_te)).items()},
        })

    # Reference baselines (never selected).
    dummy = _pipeline(DummyRegressor(strategy="mean"), numeric, categorical).fit(X_tr, y_tr)
    baselines = [
        {"model": "Mean baseline", **{f"test_{k}": v for k, v in _regression_metrics(y_te, dummy.predict(X_te)).items()}},
        {"model": "Domain baseline (Final = Previous CGPA)",
         **{f"test_{k}": v for k, v in _regression_metrics(y_te, _PreviousCgpaBaseline().predict(X_te)).items()}},
    ]

    # Selection uses CV on TRAIN only; the test set never influences it.
    chosen = min(rows, key=lambda r: r["cv_mae_mean"])["model"]
    for row in rows:
        row["selected"] = row["model"] == chosen
    pipe = fitted[chosen]

    cal_resid = np.abs(y_cal - pipe.predict(X_cal))
    q = conformal_quantile(cal_resid)
    test_pred = pipe.predict(X_te)
    test_resid = np.abs(y_te - test_pred)
    coverage = float((test_resid <= q).mean())

    # Permutation importance on held-out test data (increase in MAE when shuffled).
    imp = permutation_importance(pipe, X_te, y_te, scoring="neg_mean_absolute_error",
                                 n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    total = float(np.clip(imp.importances_mean, 0, None).sum()) or 1.0
    importance = sorted(
        [{"feature": f, "mae_increase": _r(m), "mae_increase_std": _r(s),
          "relative_importance_pct": _r(max(m, 0) / total * 100, 2)}
         for f, m, s in zip(X_te.columns, imp.importances_mean, imp.importances_std)],
        key=lambda d: d["mae_increase"], reverse=True,
    )

    mean_mae = baselines[0]["test_mae"]
    dom_mae = baselines[1]["test_mae"]
    chosen_mae = next(r for r in rows if r["selected"])["test_mae"]

    summary = {
        "chosen_model": chosen,
        "selection_rule": "lowest 5-fold CV MAE on the training split",
        "models": rows,
        "baselines": baselines,
        "test_metrics": _regression_metrics(y_te, test_pred),
        "test_mae_bootstrap_ci95": bootstrap_ci(test_resid),
        "error_reduction_vs_mean_pct": _r((1 - chosen_mae / mean_mae) * 100, 1),
        "error_reduction_vs_previous_cgpa_pct": _r((1 - chosen_mae / dom_mae) * 100, 1),
        "conformal": {
            "method": "split conformal (absolute residuals, finite-sample corrected)",
            "alpha": CONFORMAL_ALPHA,
            "half_width": _r(q),
            "calibration_n": int(len(y_cal)),
            "target_coverage": 1 - CONFORMAL_ALPHA,
            "empirical_test_coverage": _r(coverage),
        },
        "feature_importance": importance,
    }
    return pipe, summary, test_pred, q


def _gender_ablation(X_tr, y_tr, X_te, y_te, numeric, categorical, chosen_name: str) -> dict[str, Any]:
    """Does using Gender improve accuracy? Evidence for excluding it from the model."""
    est = {
        "Linear Regression": LinearRegression, "Ridge Regression": Ridge,
        "Random Forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }[chosen_name]
    num = list(numeric)
    cat = list(categorical)
    without = _pipeline(est(), num, [c for c in cat if c != "Gender"]).fit(X_tr, y_tr)
    with_g = _pipeline(est(), num, cat if "Gender" in cat else cat + ["Gender"]).fit(X_tr, y_tr)
    mae_without = mean_absolute_error(y_te, without.predict(X_te))
    mae_with = mean_absolute_error(y_te, with_g.predict(X_te))
    return {
        "test_mae_without_gender": _r(mae_without),
        "test_mae_with_gender": _r(mae_with),
        "mae_gain_from_gender": _r(mae_with - mae_without),
        "conclusion": ("Gender gives no meaningful accuracy gain, so it is excluded from the model."
                       if mae_without - mae_with < 0.002 else
                       "Gender improves accuracy; excluded anyway as a protected attribute (policy decision)."),
    }


# ── risk classification ──────────────────────────────────────────────────────

def _train_risk(X_tr, y_tr, X_cal, y_cal, X_te, y_te, numeric, categorical):
    n_pos_tr = int(y_tr.sum())
    folds = max(2, min(5, n_pos_tr))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=1),
    }
    rows, fitted = [], {}
    for name, est in candidates.items():
        pipe = _pipeline(est, numeric, categorical)
        ap = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="average_precision")
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        rows.append({"model": name, "cv_pr_auc_mean": _r(ap.mean()), "cv_pr_auc_std": _r(ap.std()), "cv_folds": folds})
    chosen = max(rows, key=lambda r: r["cv_pr_auc_mean"])["model"]
    for row in rows:
        row["selected"] = row["model"] == chosen
    base = fitted[chosen]

    # Platt (sigmoid) calibration on the held-out calibration split. Sigmoid is
    # used rather than isotonic because positives are rare: isotonic overfits.
    calibrated, calibration_method = base, "none (too few calibration positives)"
    if int(y_cal.sum()) >= 3 and int((1 - y_cal).sum()) >= 3:
        calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        calibrated.fit(X_cal, y_cal)
        calibration_method = "Platt scaling (sigmoid) on held-out calibration split"

    cal_prob = calibrated.predict_proba(X_cal)[:, 1]
    # Decision threshold: highest cut-off that still catches TARGET_RECALL of calibration positives.
    threshold = 0.5
    pos_scores = np.sort(cal_prob[y_cal == 1])
    if len(pos_scores):
        k = int(math.floor((1 - TARGET_RECALL) * len(pos_scores)))
        threshold = float(min(0.5, pos_scores[k]))
    threshold = max(threshold, 0.01)

    prob = calibrated.predict_proba(X_te)[:, 1]
    raw_prob = base.predict_proba(X_te)[:, 1]
    pred = (prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_te == 1)).sum()); fp = int(((pred == 1) & (y_te == 0)).sum())
    fn = int(((pred == 0) & (y_te == 1)).sum()); tn = int(((pred == 0) & (y_te == 0)).sum())
    n_pos = int(y_te.sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ece_cal, bins = expected_calibration_error(y_te, prob)
    ece_raw, _ = expected_calibration_error(y_te, raw_prob)

    summary = {
        "chosen_model": chosen,
        "selection_rule": "highest 5-fold CV PR-AUC on the training split (class imbalance aware)",
        "models": rows,
        "calibration_method": calibration_method,
        "decision_threshold": _r(threshold),
        "threshold_rule": f"highest cut-off retaining >= {int(TARGET_RECALL * 100)}% recall on the calibration split",
        "label_definition": f"{TARGET} < {RISK_THRESHOLD} (project assumption, not university policy)",
        "test_positives": n_pos,
        "test_total": int(len(y_te)),
        "test_metrics": {
            "recall": _r(recall), "recall_ci95_wilson": wilson_interval(tp, n_pos),
            "precision": _r(precision), "f1": _r(f1),
            "roc_auc": _r(roc_auc_score(y_te, prob)) if 0 < n_pos < len(y_te) else None,
            "pr_auc": _r(average_precision_score(y_te, prob)) if n_pos else None,
            "brier_calibrated": _r(brier_score_loss(y_te, prob)),
            "brier_uncalibrated": _r(brier_score_loss(y_te, raw_prob)),
            "ece_calibrated": _r(ece_cal), "ece_uncalibrated": _r(ece_raw),
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "prevalence_test_pct": _r(n_pos / len(y_te) * 100, 2),
        "reliability_bins": bins,
        "caveat": (f"Only {n_pos} positive cases in the test split: recall carries a wide confidence "
                   f"interval {wilson_interval(tp, n_pos)}. Treat risk scores as triage hints, not decisions."),
    }
    return calibrated, summary, prob, threshold


# ── fairness ─────────────────────────────────────────────────────────────────

def _fairness_audit(X_te: pd.DataFrame, y_te: np.ndarray, y_pred: np.ndarray, risk_flag: np.ndarray,
                    y_risk: np.ndarray, full_frame: pd.DataFrame) -> dict[str, Any]:
    overall_mae = mean_absolute_error(y_te, y_pred)
    audits: dict[str, Any] = {}
    for attr in ["Gender", "Major"]:
        if attr not in full_frame.columns:
            continue
        groups = []
        for value, idx in full_frame.groupby(attr).groups.items():
            pos = full_frame.index.get_indexer(idx)
            if len(pos) < 20:
                continue
            err = y_te[pos] - y_pred[pos]
            n_pos = int(y_risk[pos].sum())
            caught = int(((risk_flag[pos] == 1) & (y_risk[pos] == 1)).sum())
            groups.append({
                "group": str(value), "n": int(len(pos)),
                "mae": _r(np.abs(err).mean()),
                "mean_signed_error": _r(err.mean()),  # >0 means model under-predicts the group
                "flag_rate_pct": _r(risk_flag[pos].mean() * 100, 2),
                "actual_risk_rate_pct": _r(y_risk[pos].mean() * 100, 2),
                "recall": _r(caught / n_pos) if n_pos else None,
                "positives": n_pos,
            })
        if not groups:
            continue
        maes = [g["mae"] for g in groups]
        flags = [g["flag_rate_pct"] for g in groups]
        audits[attr] = {
            "groups": sorted(groups, key=lambda g: g["group"]),
            "max_mae_gap": _r(max(maes) - min(maes)),
            "max_mae_ratio": _r(max(maes) / max(min(maes), 1e-9), 3),
            "max_flag_rate_gap_pct_points": _r(max(flags) - min(flags), 2),
            "within_20pct_of_overall_mae": bool(all(abs(m - overall_mae) / overall_mae <= 0.20 for m in maes)),
        }
    audits["note"] = ("Group sizes in the held-out split are small, especially for the rare at-risk class; "
                      "gaps are indicative, not statistically conclusive. Gender is not a model input.")
    return audits


# ── public API ───────────────────────────────────────────────────────────────

def train_all(data: pd.DataFrame, root: Path, data_source: str, source_detail: str = "") -> dict[str, Any]:
    """Train, evaluate and persist everything. ``data_source``: 'real' | 'synthetic'."""
    if data_source not in {"real", "synthetic"}:
        raise ValueError("data_source must be 'real' or 'synthetic'")
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    input_cols = [c for c in data.columns if c not in {TARGET, IDENTIFIER}]
    model_cols = [c for c in input_cols if c not in EXCLUDED_FROM_MODEL]
    numeric = [c for c in model_cols if pd.api.types.is_numeric_dtype(data[c])]
    categorical = [c for c in model_cols if c not in numeric]

    X, y = data[input_cols], data[TARGET].astype(float).to_numpy()
    y_risk = (y < RISK_THRESHOLD).astype(int)
    strat = y_risk if y_risk.sum() >= 3 else None
    X_tr, X_rest, y_tr, y_rest, r_tr, r_rest = train_test_split(
        X, y, y_risk, test_size=0.40, random_state=RANDOM_STATE, stratify=strat)
    strat_rest = r_rest if r_rest.sum() >= 2 else None
    X_cal, X_te, y_cal, y_te, r_cal, r_te = train_test_split(
        X_rest, y_rest, r_rest, test_size=0.50, random_state=RANDOM_STATE, stratify=strat_rest)
    X_te = X_te.reset_index(drop=True)

    reg_pipe, reg_summary, test_pred, q = _train_regression(X_tr, y_tr, X_cal, y_cal, X_te, y_te, numeric, categorical)
    ablation = _gender_ablation(X_tr, y_tr, X_te, y_te, numeric, categorical, reg_summary["chosen_model"]) \
        if "Gender" in input_cols else None
    risk_pipe, risk_summary, risk_prob, threshold = _train_risk(X_tr, r_tr, X_cal, r_cal, X_te, r_te, numeric, categorical)
    risk_flag = (risk_prob >= threshold).astype(int)
    fairness = _fairness_audit(X_te, y_te, test_pred, risk_flag, r_te, X_te)
    if ablation:
        fairness["gender_ablation"] = ablation

    # Inputs the model has seen: used for out-of-distribution warnings.
    feature_ranges = {c: [_r(X_tr[c].min(), 3), _r(X_tr[c].max(), 3)] for c in numeric}
    known_categories = {c: sorted(map(str, X_tr[c].dropna().unique())) for c in categorical}
    if "Gender" in input_cols:
        known_categories["Gender"] = sorted(map(str, X_tr["Gender"].dropna().unique()))
    background = X_tr.sample(n=min(100, len(X_tr)), random_state=RANDOM_STATE).reset_index(drop=True)

    versions = {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__}
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = {
        "schema_version": SCHEMA_VERSION,
        "data_source": data_source,
        "data_source_detail": source_detail,
        "trained_at": trained_at,
        "random_state": RANDOM_STATE,
        "features": input_cols,
        "model_features": model_cols,
        "excluded_from_model": [c for c in EXCLUDED_FROM_MODEL if c in input_cols],
        "excluded_columns": [IDENTIFIER, TARGET],
        "feature_ranges": feature_ranges,
        "known_categories": known_categories,
        "explainer_background": background.to_dict(orient="records"),
        "package_versions": versions,
    }
    split_info = {"train": int(len(X_tr)), "calibration": int(len(X_cal)), "test": int(len(X_te)),
                  "train_pct": 60, "calibration_pct": 20, "test_pct": 20, "stratified_on": "risk label"}

    model_dir = Path(root) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    reg_meta = {
        **common,
        "task": "Final_CGPA regression",
        "estimator": reg_summary["chosen_model"],
        "selection_metric": "5-fold CV MAE on training split",
        "training_records": int(len(X_tr)),
        "target_range": [_r(y_tr.min(), 3), _r(y_tr.max(), 3)],
        "conformal_half_width_95": reg_summary["conformal"]["half_width"],
        "empirical_test_coverage_95": reg_summary["conformal"]["empirical_test_coverage"],
        "test_mae": reg_summary["test_metrics"]["mae"],
    }
    risk_meta = {
        **common,
        "task": "academic-risk classification",
        "final_model": False,
        "model_name": risk_summary["chosen_model"],
        "calibration_method": risk_summary["calibration_method"],
        "label_rule": f"{TARGET} < {RISK_THRESHOLD}",
        "label_threshold": RISK_THRESHOLD,
        "threshold_is_official_policy": False,
        "decision_threshold": threshold,
        "training_records": int(len(X_tr)),
        "training_positive_records": int(r_tr.sum()),
        "held_out_records_not_used_for_fit": int(len(X_te)),
        "held_out_positive_records": int(r_te.sum()),
        "limitations": [
            "Risk label is a project assumption (Final CGPA < 2.0), not university policy.",
            "The at-risk class is rare; recall estimates have wide confidence intervals.",
            "Predictions are statistical estimates for advisor triage, never a sole basis for a decision.",
        ] + (["Trained on SYNTHETIC data: metrics reflect recovery of a simulation, not real students."]
             if data_source == "synthetic" else []),
    }
    for name, bundle_pipe, meta in (("final_cgpa_regression", reg_pipe, reg_meta),
                                    ("experimental_risk_classifier", risk_pipe, risk_meta)):
        joblib.dump({"pipeline": bundle_pipe, "metadata": meta}, model_dir / f"{name}.joblib")
        slim = {k: v for k, v in meta.items() if k != "explainer_background"}
        (model_dir / f"{name}_metadata.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": trained_at,
        "data": {
            "source": data_source, "source_detail": source_detail,
            "records": int(len(data)),
            "at_risk_records": int(y_risk.sum()),
            "at_risk_pct": _r(y_risk.mean() * 100, 2),
            "split": split_info,
            "target_summary": {k: _r(v, 3) for k, v in data[TARGET].describe()[["mean", "std", "min", "max"]].items()},
        },
        "regression": reg_summary,
        "risk": risk_summary,
        "fairness": fairness,
        "versions": versions,
        "integrity_statement": (
            "Every figure in this report is computed by src/training.py on the held-out test split. "
            "Re-run `python -m src.build_models` (real data) or `python -m src.build_synthetic_demo_models` to reproduce."
        ),
    }
    (model_dir / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Keep the dataset used so the dashboard database can be seeded consistently.
    processed = Path(root) / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed / "training_data.csv", index=False)
    return report
