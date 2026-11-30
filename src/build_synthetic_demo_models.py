"""Build deployment models from SYNTHETIC data (no private dataset required).

Used by the Docker/Render build and CI. Artifacts and the evaluation report are
stamped ``data_source = "synthetic"``; the UI shows a visible badge so nobody
mistakes these metrics for performance on real students.
"""

from __future__ import annotations

from pathlib import Path

from src.synthetic_data import N_SYNTHETIC, RANDOM_STATE, generate_synthetic_data
from src.training import train_all


def build_all(project_root: Path | None = None) -> list[Path]:
    root = project_root or Path(__file__).resolve().parents[1]
    data = generate_synthetic_data(N_SYNTHETIC, RANDOM_STATE)
    report = train_all(
        data, root, data_source="synthetic",
        source_detail=f"src/synthetic_data.py, n={N_SYNTHETIC}, seed={RANDOM_STATE}",
    )
    print(f"  regression: {report['regression']['chosen_model']}  "
          f"test MAE={report['regression']['test_metrics']['mae']}")
    print(f"  risk:       {report['risk']['chosen_model']}  "
          f"recall={report['risk']['test_metrics']['recall']} "
          f"({report['risk']['test_positives']} test positives)")
    models = root / "models"
    return [models / "final_cgpa_regression.joblib", models / "experimental_risk_classifier.joblib"]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for p in build_all(root):
        print(f"  {p.relative_to(root)}")
