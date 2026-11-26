"""Stage 3 - derive columns and split by school.

Adds the peer-context feature, the at-risk label and the socio-economic
quartile used in the bias audit, then writes train / validation / test files.
The split is grouped by school so that no school appears in two sets.

Usage:
    python -m src.data.prepare --config configs/config.yaml
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.utils import config_arg_parser, ensure_dir, get_logger, load_config

log = get_logger("prepare")

LABEL = "AT_RISK"


def add_derived_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add SCH_MEAN_ESCS, AT_RISK and ESCS_QUARTILE. None of them uses test scores as an input feature."""
    df = df.copy()
    school, score = cfg["ids"]["school"], cfg["target"]["score"]

    df = df[df[score].notna()].reset_index(drop=True)

    if "ESCS" in df.columns:
        # Peer context: mean socio-economic index of the sampled students in
        # the same school. It is built from a background variable only, so it
        # carries no information about any student's test score.
        df["SCH_MEAN_ESCS"] = df.groupby(school)["ESCS"].transform("mean")
        # Quartiles are for the bias audit only; they are never a model input.
        df["ESCS_QUARTILE"] = pd.qcut(df["ESCS"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]).astype(object)

    df[LABEL] = (df[score] < cfg["target"]["at_risk_threshold"]).astype(int)
    return df


def split_by_school(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train / validation / test split with whole schools kept together."""
    school, seed = cfg["ids"]["school"], cfg["seed"]
    test_size, val_size = cfg["split"]["test_size"], cfg["split"]["val_size"]

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, groups=df[school]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]

    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    train_idx, val_idx = next(inner.split(rest, groups=rest[school]))
    return rest.iloc[train_idx], rest.iloc[val_idx], test


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    df = add_derived_columns(pd.read_parquet(cfg["paths"]["interim"]), cfg)
    train, val, test = split_by_school(df, cfg)

    out = ensure_dir(cfg["paths"]["processed_dir"])
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(out / f"{name}.parquet", index=False)
        log.info("%-5s %5d students | %3d schools | at-risk rate %.1f%%",
                 name, len(part), part[cfg["ids"]["school"]].nunique(), 100 * part[LABEL].mean())


if __name__ == "__main__":
    main()
