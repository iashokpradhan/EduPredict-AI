"""Database seeding for EduPredict AI.

The analytics database is filled from the *same dataset the models were trained
on* (``data/processed/training_data.csv``, written by ``src.training``), so the
dashboard, the models and the evaluation report always describe one cohort.
No fabricated prediction logs are inserted: the audit history starts empty.

Usage:
    python -m src.seed_db
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.db import get_connection, get_database_engine_type, get_database_url, initialize_core_database

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("seed_db")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "Student_data.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "training_data.csv"

_STUDENT_COLUMNS = ["Student_ID", "Gender", "Age", "Major"]
_RECORD_COLUMNS = ["Student_ID", "Attendance_Pct", "Study_Hours_Per_Day", "Previous_CGPA",
                   "Sleep_Hours", "Social_Hours_Week", "Final_CGPA"]


def insert_cohort(df: pd.DataFrame, database_url: str | None = None) -> int:
    """Insert students + academic records; returns rows inserted (0 if already seeded)."""
    target = database_url or get_database_url()
    engine = get_database_engine_type(target)
    df = df.copy()
    df["Age"] = df["Age"].astype(int)
    students = list(df[_STUDENT_COLUMNS].itertuples(index=False, name=None))
    records = list(df[_RECORD_COLUMNS].itertuples(index=False, name=None))
    records = [(r[0], *map(float, r[1:])) for r in records]

    with get_connection(target) as conn:
        if conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] > 0:
            return 0
        if engine == "postgresql":
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO students (student_id, gender, age, major) VALUES (%s,%s,%s,%s) "
                                "ON CONFLICT (student_id) DO NOTHING", students)
                cur.executemany("INSERT INTO academic_records (student_id, attendance_pct, study_hours_per_day, "
                                "previous_cgpa, sleep_hours, social_hours_week, final_cgpa) "
                                "VALUES (%s,%s,%s,%s,%s,%s,%s)", records)
        else:
            conn.executemany("INSERT OR IGNORE INTO students (student_id, gender, age, major) VALUES (?,?,?,?)", students)
            conn.executemany("INSERT INTO academic_records (student_id, attendance_pct, study_hours_per_day, "
                             "previous_cgpa, sleep_hours, social_hours_week, final_cgpa) "
                             "VALUES (?,?,?,?,?,?,?)", records)
    LOGGER.info("Seeded %d students and academic records.", len(df))
    return len(df)


def seed_cohort_from_training_data(project_root: Path | None = None, database_url: str | None = None) -> int:
    """Seed from the dataset the models were trained on, if the DB is still empty."""
    root = project_root or PROJECT_ROOT
    path = root / "data" / "processed" / "training_data.csv"
    if not path.is_file():
        LOGGER.info("No training dataset at %s; cohort analytics will report no data.", path)
        return 0
    return insert_cohort(pd.read_csv(path), database_url)


def seed_database(database_url: str | None = None, limit: int | None = None) -> None:
    """CLI entry: prefer the authorised raw dataset, else the training copy."""
    target = database_url or get_database_url()
    initialize_core_database(target)
    source = RAW_PATH if RAW_PATH.is_file() else PROCESSED_PATH
    if not source.is_file():
        LOGGER.warning("No dataset found. Run `python -m src.build_synthetic_demo_models` first.")
        return
    df = pd.read_csv(source)
    if limit:
        df = df.head(limit)
    if insert_cohort(df, target) == 0:
        LOGGER.info("Database already contains students; nothing to do.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed EduPredict AI database.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows to insert.")
    parser.add_argument("--url", type=str, default=None, help="Target database URL.")
    args = parser.parse_args()
    seed_database(database_url=args.url, limit=args.limit)


if __name__ == "__main__":
    main()
