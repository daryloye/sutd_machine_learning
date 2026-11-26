"""Generate a SYNTHETIC stand-in for the Singapore extract.

Purpose: let anyone smoke-test the full pipeline (and the unit tests) without
downloading the 2 GB OECD file. The numbers are invented. Nothing produced
from this file may be reported as a result; every downstream output is
stamped with data_source = "synthetic".

Usage:
    python -m src.data.make_synthetic --config configs/config.yaml              # stands in for 2022
    python -m src.data.make_synthetic --config configs/config.yaml --external   # stands in for 2025
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import config_arg_parser, ensure_dir, get_logger, load_config

log = get_logger("make_synthetic")

N_STUDENTS = 6606
N_SCHOOLS = 164
DERIVED = {"SCH_MEAN_ESCS", "ESCS_QUARTILE"}


def make_synthetic(cfg: dict, n_students: int = N_STUDENTS, n_schools: int = N_SCHOOLS,
                   later_cycle: bool = False) -> pd.DataFrame:
    """Invent a student table with the configured column names.

    later_cycle=True imitates a later PISA cycle for the out-of-time test: a
    different cohort (new seed), a lower maths mean and a small shift in
    background, one maths scale dropped from the questionnaire, and science
    plausible values added for the science track.
    """
    rng = np.random.default_rng(cfg["seed"] + (2025 if later_cycle else 0))
    ids = cfg["ids"]

    school_ids = rng.integers(0, n_schools, size=n_students)
    school_effect = rng.normal(0, 25, size=n_schools)
    school_ses = rng.normal(0, 0.4, size=n_schools)

    df = pd.DataFrame({
        ids["country"]: cfg["country"],
        ids["school"]: 70200000 + school_ids,
        ids["student"]: 70200000 + np.arange(n_students),
        cfg["weight"]: rng.uniform(4, 9, size=n_students),
    })

    # Numeric features: standard-normal indices, ESCS shifted by school.
    for col in cfg["features"]["numeric"]:
        if col in DERIVED:
            continue
        df[col] = rng.normal(0, 1, size=n_students)
    df["ESCS"] = 0.3 + school_ses[school_ids] + rng.normal(0, 0.8, size=n_students)
    df["AGE"] = rng.uniform(15.3, 16.2, size=n_students)
    df["GRADE"] = rng.choice([-1, 0, 1], p=[0.08, 0.85, 0.07], size=n_students)
    # School-level columns must be constant within a school.
    for col in ["SCHSIZE", "STRATIO", "CLSIZE", "EDUSHORT", "STAFFSHORT"]:
        if col in df.columns:
            per_school = rng.normal(0, 1, size=n_schools)
            df[col] = per_school[school_ids]

    categorical_levels = {
        "ST004D01T": ([1, 2], [0.49, 0.51]),
        "IMMIG": ([1, 2, 3], [0.72, 0.10, 0.18]),
        "HISCED": ([2, 3, 4, 5, 6, 7, 8], [0.05, 0.10, 0.20, 0.15, 0.25, 0.20, 0.05]),
        "REPEAT": ([0, 1], [0.95, 0.05]),
        "MISSSC": ([0, 1], [0.93, 0.07]),
        "LANGN": ([313, 316, 344, 602], [0.55, 0.30, 0.10, 0.05]),
        "SCHLTYPE": ([1, 2, 3], [0.05, 0.20, 0.75]),
    }
    for col in cfg["features"]["categorical"]:
        levels, probs = categorical_levels.get(col, ([0, 1], [0.5, 0.5]))
        df[col] = rng.choice(levels, p=probs, size=n_students).astype(float)
    if "SCHLTYPE" in df.columns:
        per_school = rng.choice([1, 2, 3], p=[0.05, 0.20, 0.75], size=n_schools).astype(float)
        df["SCHLTYPE"] = per_school[school_ids]

    def col(name: str) -> np.ndarray:
        return df[name].to_numpy() if name in df.columns else np.zeros(n_students)

    signal = (
        (563 if later_cycle else 575)
        + 32 * col("ESCS")
        + 28 * col("MATHEFF")
        - 14 * col("ANXMAT")
        + 8 * col("DISCLIM")
        - 10 * col("SKIPPING")
        + 15 * col("GRADE")
        - 35 * col("REPEAT")
        + school_effect[school_ids]
    )
    true_score = signal + rng.normal(0, 85, size=n_students)
    target_pvs = [cfg["target"]["score"], *cfg["target"]["extra_pvs"]]
    for pv in target_pvs:
        df[pv] = true_score + rng.normal(0, 25, size=n_students)  # plausible-value noise

    if later_cycle:
        # Science scores, correlated with maths but with their own drivers.
        science = (560 + 30 * col("ESCS") + 12 * col("MATHEFF") + 10 * col("CURIOAGR")
                   - 8 * col("SKIPPING") + 0.6 * school_effect[school_ids] + rng.normal(0, 80, size=n_students))
        for pv in ["PV1SCIE", "PV2SCIE", "PV3SCIE"]:
            if pv not in target_pvs:
                df[pv] = science + rng.normal(0, 25, size=n_students)
        target_pvs = target_pvs + [c for c in ["PV1SCIE", "PV2SCIE", "PV3SCIE"] if c not in target_pvs]
        df["ESCS"] = df["ESCS"] + 0.1          # a small background drift between cycles
        if "ANXMAT" in df.columns:
            df["ANXMAT"] = np.nan              # a maths scale not asked in the later cycle

    # Missing values, including two scales missing for about half the sample
    # to imitate PISA's rotated questionnaire design.
    feature_cols = [c for c in df.columns if c not in
                    {ids["country"], ids["school"], ids["student"], cfg["weight"], *target_pvs}]
    for c in feature_cols:
        rate = 0.55 if c in {"CURIOAGR", "GROSAGR"} else rng.uniform(0.01, 0.08)
        df.loc[rng.random(n_students) < rate, c] = np.nan

    df["DATA_SOURCE"] = "synthetic"
    return df


def main() -> None:
    parser = config_arg_parser(__doc__)
    parser.add_argument("--external", action="store_true", help="write the later-cycle stand-in instead")
    args = parser.parse_args()
    cfg = load_config(args.config)
    df = make_synthetic(cfg, later_cycle=args.external)
    out = Path(cfg["external_test"]["interim"] if args.external else cfg["paths"]["interim"])
    ensure_dir(out.parent)
    df.to_parquet(out, index=False)
    log.warning("Wrote SYNTHETIC data to %s - for smoke tests only, not for results.", out)


if __name__ == "__main__":
    main()
