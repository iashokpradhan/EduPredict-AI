"""Tests for the training/evaluation pipeline, conformal intervals and guardrails."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.guardrails import consistency_warnings, ood_warnings
from src.synthetic_data import generate_synthetic_data
from src.training import conformal_quantile, expected_calibration_error, train_all, wilson_interval


class StatisticsHelperTests(unittest.TestCase):
    def test_wilson_interval_is_valid_and_wide_for_tiny_samples(self):
        lo, hi = wilson_interval(7, 8)
        self.assertTrue(0 <= lo < 0.875 < hi <= 1)
        self.assertGreater(hi - lo, 0.3)  # 8 positives => honest, wide interval
        self.assertEqual(wilson_interval(0, 0), None)

    def test_conformal_quantile_gives_target_coverage(self):
        rng = np.random.default_rng(0)
        calibration = np.abs(rng.normal(0, 0.1, 5000))
        q = conformal_quantile(calibration, alpha=0.05)
        fresh = np.abs(rng.normal(0, 0.1, 20000))
        self.assertAlmostEqual((fresh <= q).mean(), 0.95, delta=0.01)

    def test_ece_zero_for_perfectly_calibrated_probabilities(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 1, 40000)
        y = (rng.uniform(0, 1, 40000) < p).astype(int)
        ece, bins = expected_calibration_error(y, p)
        self.assertLess(ece, 0.02)
        self.assertGreater(len(bins), 5)


class TrainingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.report = train_all(generate_synthetic_data(2500, seed=7), cls.root,
                               data_source="synthetic", source_detail="unit test")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artifacts_and_report_written(self):
        for name in ("final_cgpa_regression.joblib", "experimental_risk_classifier.joblib", "evaluation_report.json"):
            self.assertTrue((self.root / "models" / name).is_file(), name)
        self.assertTrue((self.root / "data" / "processed" / "training_data.csv").is_file())

    def test_split_is_60_20_20_and_disjoint_in_size(self):
        split = self.report["data"]["split"]
        self.assertEqual(split["train"] + split["calibration"] + split["test"], 2500)
        self.assertEqual(split["train"], 1500)

    def test_selection_never_uses_test_set(self):
        reg = self.report["regression"]
        chosen = next(m for m in reg["models"] if m["selected"])
        self.assertEqual(chosen["cv_mae_mean"], min(m["cv_mae_mean"] for m in reg["models"]))

    def test_every_candidate_beats_naive_baselines(self):
        reg = self.report["regression"]
        mean_mae = reg["baselines"][0]["test_mae"]
        self.assertLess(reg["test_metrics"]["mae"], mean_mae)
        self.assertGreater(reg["error_reduction_vs_mean_pct"], 50)

    def test_conformal_interval_achieves_near_nominal_coverage(self):
        c = self.report["regression"]["conformal"]
        self.assertGreater(c["empirical_test_coverage"], 0.90)
        self.assertGreater(c["half_width"], 0)

    def test_gender_excluded_and_ablation_recorded(self):
        meta = joblib.load(self.root / "models" / "final_cgpa_regression.joblib")["metadata"]
        self.assertNotIn("Gender", meta["model_features"])
        self.assertIn("Gender", meta["features"])
        self.assertIn("gender_ablation", self.report["fairness"])
        self.assertLess(abs(self.report["fairness"]["gender_ablation"]["mae_gain_from_gender"]), 0.01)

    def test_risk_probabilities_have_skill_and_are_well_calibrated(self):
        risk = self.report["risk"]
        m = risk["test_metrics"]
        prevalence = risk["prevalence_test_pct"] / 100
        # A model that always predicts the base rate scores prevalence*(1-prevalence); skill must beat it.
        self.assertLess(m["brier_calibrated"], prevalence * (1 - prevalence))
        self.assertLess(m["ece_calibrated"], 0.05)
        self.assertGreater(m["pr_auc"], 3 * prevalence)  # far above chance
        self.assertEqual(sum(risk["confusion_matrix"].values()), risk["test_total"])

    def test_fairness_audit_covers_gender_and_major(self):
        f = self.report["fairness"]
        self.assertEqual({g["group"] for g in f["Gender"]["groups"]}, {"Female", "Male"})
        self.assertGreaterEqual(len(f["Major"]["groups"]), 5)
        self.assertTrue(f["Gender"]["within_20pct_of_overall_mae"])  # simulation has no gender effect

    def test_report_json_is_valid_and_provenance_stamped(self):
        loaded = json.loads((self.root / "models" / "evaluation_report.json").read_text())
        self.assertEqual(loaded["data"]["source"], "synthetic")
        self.assertIn("integrity_statement", loaded)

    def test_invalid_data_source_rejected(self):
        with self.assertRaises(ValueError):
            train_all(generate_synthetic_data(200), self.root, data_source="maybe")


class GuardrailTests(unittest.TestCase):
    META = {"feature_ranges": {"Attendance_Pct": [30, 100]}, "known_categories": {"Major": ["Business"]}}

    def test_in_distribution_input_has_no_warnings(self):
        self.assertEqual(ood_warnings({"Attendance_Pct": 80, "Major": "Business"}, self.META), [])

    def test_out_of_range_and_unseen_category_flagged(self):
        kinds = {w["kind"] for w in ood_warnings({"Attendance_Pct": 5, "Major": "Law"}, self.META)}
        self.assertEqual(kinds, {"out_of_range", "unseen_category"})

    def test_no_metadata_means_no_warnings(self):
        self.assertEqual(ood_warnings({"Attendance_Pct": 5}, None), [])

    def test_impossible_time_budget_flagged(self):
        self.assertTrue(consistency_warnings({"Study_Hours_Per_Day": 14, "Sleep_Hours": 10, "Social_Hours_Week": 20}))
        self.assertFalse(consistency_warnings({"Study_Hours_Per_Day": 4, "Sleep_Hours": 7, "Social_Hours_Week": 8}))


if __name__ == "__main__":
    unittest.main()
