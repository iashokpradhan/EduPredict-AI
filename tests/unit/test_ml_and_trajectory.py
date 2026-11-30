"""Unit tests for ML benchmark and longitudinal trajectory modules."""

import unittest
from fastapi.testclient import TestClient

from src import api
from src.trajectory import project_longitudinal_trajectory


class MlBenchmarkAndTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api.app)

    def test_trajectory_projection_calculation(self):
        res = project_longitudinal_trajectory(
            semester_cgpAs=[3.2, 3.4, 3.5],
            current_study_hours=5.0,
            current_attendance_pct=92.0,
            remaining_semesters=3,
        )
        self.assertEqual(res["completed_semesters"], 3)
        self.assertEqual(len(res["projected_semesters"]), 3)
        self.assertGreaterEqual(res["estimated_graduation_cgpa"], 3.2)
        self.assertEqual(res["momentum_status"], "accelerating")

    def test_diagnostics_come_from_computed_report(self):
        with TestClient(api.app) as client:
            res = client.get("/api/v1/models/diagnostics")
            self.assertEqual(res.status_code, 200)
            report = res.json()
            self.assertIn(report["data"]["source"], {"real", "synthetic"})
            reg = report["regression"]
            self.assertTrue(any(m["selected"] for m in reg["models"]))
            self.assertLessEqual(reg["conformal"]["empirical_test_coverage"], 1.0)
            # coverage of a 95 % conformal interval should be close to nominal
            self.assertGreater(reg["conformal"]["empirical_test_coverage"], 0.88)
            self.assertIn("recall_ci95_wilson", report["risk"]["test_metrics"])
            self.assertIn("Gender", report["fairness"])

    def test_external_benchmark_shows_nothing_until_run(self):
        with TestClient(api.app) as client:
            body = client.get("/api/v1/models/external-benchmark").json()
            self.assertIn(body["status"], {"not_run", "evaluated"})
            if body["status"] == "not_run":
                self.assertNotIn("results", body)

    def test_model_card_flags_synthetic_data(self):
        with TestClient(api.app) as client:
            card = client.get("/api/v1/models/card").json()
            if card["data"]["source"] == "synthetic":
                self.assertIn("SYNTHETIC", card["data"]["warning"])
            self.assertTrue(card["out_of_scope"])

    def test_api_trajectory_endpoint(self):
        payload = {
            "semester_cgpas": [3.10, 3.30, 3.45],
            "study_hours": 4.5,
            "attendance_pct": 88.0,
            "remaining_semesters": 4,
        }
        res = self.client.post("/api/v1/analytics/trajectory", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("estimated_graduation_cgpa", data)
        self.assertIn("honors_tier_forecast", data)
