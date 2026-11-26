"""Stage 2 - validate the extracted table before anything is trained on it.

Fails loudly (non-zero exit) on structural problems and prints a missingness
report so that feature decisions are made with eyes open.

Usage:
    python -m src.data.validate --config configs/config.yaml
"""
from __future__ import annotations

import sys

import pandas as pd

from src.utils import all_feature_names, config_arg_parser, ensure_dir, get_logger, load_config

log = get_logger("validate")

SCORE_RANGE = (0, 1000)  # PISA scales are centred near 500; values outside this are errors


def validate(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Return a list of error messages; an empty list means the data passed."""
    ids, target = cfg["ids"], cfg["target"]["score"]
    errors: list[str] = []

    for col in [ids["school"], ids["student"], target]:
        if col not in df.columns:
            errors.append(f"required column missing: {col}")
    if errors:
        return errors

    if df.empty:
        errors.append("table is empty")
    if df[ids["student"]].duplicated().any():
        errors.append("duplicate student ids")
    if ids["country"] in df.columns and set(df[ids["country"]].astype(str).str.strip()) != {cfg["country"]}:
        errors.append(f"rows from countries other than {cfg['country']}")
    if df[target].isna().mean() > 0.01:
        errors.append(f"more than 1% of {target} is missing")
    lo, hi = SCORE_RANGE
    if not df[target].dropna().between(lo, hi).all():
        errors.append(f"{target} outside [{lo}, {hi}]")
    if df[ids["school"]].nunique() < 10:
        errors.append("fewer than 10 schools - a grouped split is not meaningful")

    present = [c for c in all_feature_names(cfg) if c in df.columns]
    if len(present) < 5:
        errors.append(f"only {len(present)} configured features found - check column names")
    return errors


def missingness_report(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Share of missing values per configured feature, worst first."""
    present = [c for c in all_feature_names(cfg) if c in df.columns]
    report = df[present].isna().mean().sort_values(ascending=False).rename("missing_share").to_frame()
    report["over_limit"] = report["missing_share"] > cfg["max_missing"]
    return report


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    df = pd.read_parquet(cfg["paths"]["interim"])

    errors = validate(df, cfg)
    report = missingness_report(df, cfg)
    out = ensure_dir(cfg["paths"]["reports_dir"]) / "missingness.csv"
    report.to_csv(out)

    absent = [c for c in all_feature_names(cfg) if c not in df.columns and c != "SCH_MEAN_ESCS"]
    log.info("Rows: %d | schools: %d | features found: %d | features absent: %s",
             len(df), df[cfg["ids"]["school"]].nunique(), len(report), absent or "none")
    log.info("Features above the %.0f%% missing limit: %s", 100 * cfg["max_missing"],
             list(report.index[report["over_limit"]]) or "none")
    log.info("Missingness report written to %s", out)

    if errors:
        for e in errors:
            log.error("VALIDATION FAILED: %s", e)
        sys.exit(1)
    log.info("Validation passed.")


if __name__ == "__main__":
    main()
