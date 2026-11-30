"""Synthetic student-cohort generator used when no authorised dataset is present.

IMPORTANT: this data is *simulated*. Every metric computed from it measures how
well a model recovers the simulation formula below, not how well it predicts
real students. The training pipeline stamps ``data_source = "synthetic"`` into
every artifact and the UI shows that badge next to every number.

The generator is calibrated to broad cohort statistics (mean CGPA ~3.2,
~1 % of students below the 2.0 risk threshold, 5,000 rows) so that rare-class
behaviour, calibration and fairness audits are exercised realistically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SYNTHETIC = 5000

MAJORS = ["Computer Science", "Business", "Engineering", "Psychology", "Economics", "Mathematics"]


def generate_synthetic_data(n: int = N_SYNTHETIC, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n, p=[0.5, 0.5])
    age = rng.integers(18, 26, size=n).astype(float)
    major = rng.choice(MAJORS, size=n)

    prev = np.clip(rng.normal(3.09, 0.50, size=n), 1.0, 4.0)
    attendance = np.clip(83.8 + 4.9 * (prev - 3.09) / 0.5 + rng.normal(0, 9, size=n), 30, 100)
    study = np.clip(4.5 + 0.9 * (prev - 3.09) + rng.normal(0, 1.3, size=n), 0.3, 11)
    sleep = np.clip(rng.normal(7.0, 1.0, size=n), 3, 10)
    social = np.clip(8 - 0.5 * (study - 4.5) + rng.normal(0, 4, size=n), 0, 40)

    # Gender and Age deliberately have NO causal effect on the target, so a
    # fairness audit of the trained model should find none.
    final = (
        0.50
        + 0.84 * prev
        + 0.0070 * (attendance - 83.8)
        + 0.050 * (study - 4.5)
        - 0.005 * (social - 8)
        + 0.020 * (sleep - 7)
        + rng.normal(0, 0.12, size=n)
    )
    final = np.clip(final, 1.0, 4.0)

    return pd.DataFrame({
        "Student_ID": [f"S{i:05d}" for i in range(1, n + 1)],
        "Gender": gender,
        "Age": age,
        "Major": major,
        "Attendance_Pct": np.round(attendance, 1),
        "Study_Hours_Per_Day": np.round(study, 1),
        "Previous_CGPA": np.round(prev, 2),
        "Sleep_Hours": np.round(sleep, 1),
        "Social_Hours_Week": np.round(social, 1),
        "Final_CGPA": np.round(final, 2),
    })
