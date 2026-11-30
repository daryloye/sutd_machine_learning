"""Prospective intervention: flag PISA 2025 students for support from their survey answers only.

Two different questions, kept apart on purpose:
    retrospective evaluation   src/monitoring/monitor.py   uses the 2025 test scores to measure
                                                           how well the frozen model works
    prospective intervention   this module                 never sees a test score; it produces
                                                           the flags a school would act on

Test scores (PISA plausible values), the at-risk label and the target column are removed
before anything else, and scoring refuses to run if one could still reach the model. The
frozen model and its manifest threshold are used unchanged; nothing is refitted.

Writes <intervention.reports_dir>/ (git-ignored: a student-level list):
    flagged_students.csv   every student, ranked by risk: rank, ids, risk score, flag
    summary.json           counts only

Usage:
    python -m src.monitoring.intervene --config configs/monitoring.yaml
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.data.prepare import LABEL
from src.serve.predictor import Predictor
from src.utils import config_arg_parser, ensure_dir, get_logger, is_synthetic, load_config, write_json

log = get_logger("intervene")
PLAUSIBLE_VALUE = re.compile(r"^PV\d+[A-Z]")  # PISA test-score plausible values, e.g. PV1MATH, PV3SCIE


def outcome_columns(columns, cfg: dict) -> list[str]:
    """Columns that hold or are derived from a test score."""
    return [c for c in columns if PLAUSIBLE_VALUE.match(c) or c in (LABEL, cfg["target"]["score"])]


def school_context(students: pd.DataFrame, cfg: dict) -> pd.Series:
    """SCH_MEAN_ESCS for every student: the mean ESCS of the sampled students in the same school.

    Same definition as training (src/data/prepare.py), but over the whole cohort: here no
    student is left out for a missing test score. Built from a background answer only.
    """
    return students.groupby(cfg["ids"]["school"])["ESCS"].transform("mean")


def flag_students(students: pd.DataFrame, predictor: Predictor, cfg: dict) -> pd.DataFrame:
    """Rank every student by risk from survey answers only; no student is dropped for a missing score."""
    if outcome_columns(predictor.feature_names, cfg):
        raise ValueError(f"The model uses an outcome as a feature: {outcome_columns(predictor.feature_names, cfg)}")
    answers = students.drop(columns=outcome_columns(students.columns, cfg))
    if "ESCS" in answers.columns:
        answers["SCH_MEAN_ESCS"] = school_context(answers, cfg)
    scored = predictor.predict(answers)
    ids = [c for c in (cfg["ids"]["student"], cfg["ids"]["school"]) if c in answers.columns]
    ranked = pd.concat([answers[ids], scored[["at_risk_probability", "flag_for_support"]]], axis=1)
    ranked = ranked.sort_values("at_risk_probability", ascending=False, kind="stable").reset_index(drop=True)
    ranked.insert(0, "risk_rank", ranked.index + 1)
    return ranked


def run_intervention(cfg: dict) -> dict:
    predictor = Predictor(cfg["paths"]["models_dir"])
    students = pd.read_parquet(cfg["external_test"]["interim"])
    source = str(students["DATA_SOURCE"].iloc[0]) if "DATA_SOURCE" in students.columns else "unknown"
    flagged = flag_students(students, predictor, cfg)

    out_dir = ensure_dir(cfg["intervention"]["reports_dir"])
    flagged.to_csv(out_dir / "flagged_students.csv", index=False)
    summary = {
        "WARNING": ("SYNTHETIC DATA - not a result"
                    if is_synthetic(source) or is_synthetic(predictor.manifest.get("data_source")) else None),
        "data_source": source, "model_data_source": predictor.manifest.get("data_source"),
        "threshold": predictor.threshold, "n_students": len(flagged),
        "n_flagged": int(flagged["flag_for_support"].sum()),
        "flag_rate": float(flagged["flag_for_support"].mean()),
        "outcome_columns_removed": len(outcome_columns(students.columns, cfg)),
        "note": "Flags from survey answers only, for a teacher to review; not for grading or streaming.",
    }
    write_json(summary, out_dir / "summary.json")
    log.info("%d of %d students flagged for support (%.1f%%), threshold %.4f. Wrote %s",
             summary["n_flagged"], summary["n_students"], 100 * summary["flag_rate"],
             summary["threshold"], Path(out_dir) / "flagged_students.csv")
    return summary


def main() -> None:
    cfg = load_config(config_arg_parser(__doc__).parse_args().config)
    if "intervention" not in cfg:
        raise SystemExit("This config has no intervention block; use configs/monitoring.yaml.")
    missing = [str(p) for p in (Path(cfg["paths"]["models_dir"]) / "manifest.json",
                                Path(cfg["external_test"]["interim"])) if not p.exists()]
    if missing:
        raise SystemExit("Intervention needs the trained model and the new cohort's answers. Missing: "
                         + ", ".join(missing))
    run_intervention(cfg)


if __name__ == "__main__":
    main()
