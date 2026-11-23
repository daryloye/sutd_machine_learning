"""Batch scoring: rank a file of students by predicted risk.

This is how a school would realistically consume the model - once per cohort,
producing a ranked list for the student-support team to review.

Usage:
    python -m src.serve.batch_predict --input data/processed/test.parquet --output reports/ranked_students.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.serve.predictor import Predictor
from src.utils import ensure_dir, get_logger

log = get_logger("batch_predict")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV or parquet file of students")
    parser.add_argument("--output", required=True, help="CSV file to write")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--id-column", default="CNTSTUID")
    args = parser.parse_args()

    path = Path(args.input)
    students = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    scored = Predictor(args.models_dir).predict(students)
    if args.id_column in students.columns:
        scored.insert(0, args.id_column, students[args.id_column])
    scored = scored.sort_values("at_risk_probability", ascending=False).reset_index(drop=True)
    scored.insert(0, "risk_rank", scored.index + 1)

    ensure_dir(Path(args.output).parent)
    scored.to_csv(args.output, index=False)
    log.info("Scored %d students, %d flagged for support. Wrote %s",
             len(scored), int(scored["flag_for_support"].sum()), args.output)


if __name__ == "__main__":
    main()
