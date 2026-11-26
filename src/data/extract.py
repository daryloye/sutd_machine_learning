"""Stage 1 - extract the Singapore subset of a PISA cycle (2022 by default).

Reads the OECD student file (about 2 GB, all countries) in chunks, keeps only
the rows for the configured country and only the columns the project needs,
joins the school-questionnaire columns on the school id, and writes one small
parquet file.

Usage:
    python -m src.data.extract --config configs/config.yaml              # PISA 2022, training data
    python -m src.data.extract --config configs/config.yaml --external   # PISA 2025, out-of-time test
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadstat

from src.utils import all_feature_names, config_arg_parser, ensure_dir, get_logger, load_config

log = get_logger("extract")

CHUNK_SIZE = 50_000


def wanted_columns(cfg: dict) -> list[str]:
    """All raw columns the pipeline may use (ids, targets, weight, features)."""
    ids = cfg["ids"]
    cols = [ids["country"], ids["school"], ids["student"], cfg["weight"]]
    cols += [cfg["target"]["score"], *cfg["target"]["extra_pvs"]]
    cols += all_feature_names(cfg)
    cols += [c for c in cfg["audit_groups"] if c not in cols]
    cols += list(cfg.get("extra_columns", []))
    return list(dict.fromkeys(cols))  # de-duplicate, keep order


def available_columns(path: str | Path) -> list[str]:
    """Column names in an SPSS file, read from metadata only (fast)."""
    _, meta = pyreadstat.read_sav(str(path), metadataonly=True)
    return list(meta.column_names)


def read_country_rows(path: str | Path, usecols: list[str], country_col: str, country: str) -> pd.DataFrame:
    """Stream an SPSS file and keep only one country's rows."""
    parts = []
    reader = pyreadstat.read_file_in_chunks(
        pyreadstat.read_sav, str(path), chunksize=CHUNK_SIZE, usecols=usecols
    )
    for chunk, _ in reader:
        keep = chunk[chunk[country_col].astype(str).str.strip() == country]
        if len(keep):
            parts.append(keep)
    if not parts:
        raise ValueError(f"No rows found for country '{country}' in {path}")
    return pd.concat(parts, ignore_index=True)


def extract(cfg: dict) -> pd.DataFrame:
    """Build the merged student + school table for the configured country."""
    ids, paths = cfg["ids"], cfg["paths"]
    wanted = wanted_columns(cfg)

    stu_cols_all = available_columns(paths["raw_student"])
    sch_cols_all = available_columns(paths["raw_school"])

    stu_cols = [c for c in wanted if c in stu_cols_all]
    # School-file columns: anything wanted that the student file does not have.
    sch_only = [c for c in wanted if c not in stu_cols_all and c in sch_cols_all]
    sch_cols = [ids["country"], ids["school"], *sch_only]

    derived = {"SCH_MEAN_ESCS", "ESCS_QUARTILE"}  # created later in prepare.py
    missing = [c for c in wanted if c not in stu_cols_all and c not in sch_cols_all and c not in derived]
    if missing:
        log.warning("Columns named in the config but absent from both files: %s", missing)
        log.warning("Check these names against the PISA %s codebook and fix the config.", cfg.get("cycle", 2022))

    log.info("Reading student file (%d columns) ...", len(stu_cols))
    students = read_country_rows(paths["raw_student"], stu_cols, ids["country"], cfg["country"])
    log.info("Reading school file (%d columns) ...", len(sch_cols))
    schools = read_country_rows(paths["raw_school"], sch_cols, ids["country"], cfg["country"])
    schools = schools.drop(columns=[ids["country"]]).drop_duplicates(subset=ids["school"])

    merged = students.merge(schools, on=ids["school"], how="left", validate="many_to_one")
    log.info("Extracted %d students in %d schools, %d columns",
             len(merged), merged[ids["school"]].nunique(), merged.shape[1])
    return merged


def external_view(cfg: dict) -> dict:
    """The config re-pointed at the out-of-time test files (PISA 2025)."""
    ext = cfg["external_test"]
    view = dict(cfg, cycle=ext["cycle"], extra_columns=ext.get("extra_columns", []))
    view["paths"] = dict(cfg["paths"], raw_student=ext["raw_student"], raw_school=ext["raw_school"],
                         interim=ext["interim"])
    return view


def main() -> None:
    parser = config_arg_parser(__doc__)
    parser.add_argument("--external", action="store_true",
                        help="extract the out-of-time test cycle named in external_test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.external:
        cfg = external_view(cfg)
    df = extract(cfg)
    df["DATA_SOURCE"] = f"pisa{cfg.get('cycle', 2022)}"
    out = Path(cfg["paths"]["interim"])
    ensure_dir(out.parent)
    df.to_parquet(out, index=False)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
