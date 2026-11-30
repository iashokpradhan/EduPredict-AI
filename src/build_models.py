"""Train models from the authorised dataset at data/raw/Student_data.csv.

Without that file, use ``python -m src.build_synthetic_demo_models`` instead;
its artifacts are stamped ``data_source = "synthetic"`` everywhere.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.training import train_all


def build_all(project_root: Path | None = None) -> list[Path]:
    root = project_root or Path(__file__).resolve().parents[1]
    data_path = root / "data" / "raw" / "Student_data.csv"
    if not data_path.is_file():
        raise FileNotFoundError(
            "Authorized dataset is missing: data/raw/Student_data.csv. "
            "Place an authorized copy at that project-relative path before building models."
        )
    train_all(pd.read_csv(data_path), root, data_source="real",
              source_detail="data/raw/Student_data.csv (authorised institutional dataset)")
    models = root / "models"
    return [models / "final_cgpa_regression.joblib", models / "experimental_risk_classifier.joblib"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ignored local model artifacts from an authorized dataset.")
    parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    for artifact in build_all(project_root):
        print(artifact.relative_to(project_root))
    print("evaluation report: models/evaluation_report.json")


if __name__ == "__main__":
    main()
