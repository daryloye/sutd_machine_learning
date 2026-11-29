"""Offline monitoring with Evidently AI: PISA 2022 test (reference) vs PISA 2025 (current).

The frozen models, fitted pipeline and decision threshold are loaded exactly
as the API loads them (src.serve.predictor.Predictor). Nothing is refitted and
nothing under models/ or the training reports is written.

Checks, in priority order (see configs/monitoring.yaml):
    1 classification quality   recall >= tuning.recall_target is the only pass/fail rule
    2a schema / data quality    structural = absent in 2025 or missing share > max_missing
    2b data drift               Evidently per-type defaults, vs 2022 test and vs 2022 train
    3 prediction / target drift report only
    4 fairness by group         report only; a group needs min_group_size students and at-risk
                                students for recall, and min_group_size flagged for precision

Writes <monitoring.reports_dir>/: one HTML + JSON per report (including one run per
cohort, cohort_2022 and cohort_2025, dated by PISA assessment year for 2022-vs-2025
charts), summary.json (checks with PASS/FAIL, bootstrap intervals, calibration,
run metadata), feature_availability.csv, psi.csv, fairness_groups.csv (with recall
gaps) and calibration.csv. Every report also goes to the Evidently workspace, whose
dashboard has sections on one page: Evaluation Overview, Classification Quality,
Intervention Workload, Data and Prediction Drift. Fairness by group is on the companion
page (presentation.py) and in the per-group reports.

This is retrospective evaluation: it uses the 2025 test scores. The prospective flag
list for intervention comes from `make intervene`, which never sees a score.

Usage:
    python -m src.monitoring.monitor --config configs/monitoring.yaml
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import FNR, CategoryCount, Precision, Recall, RowCount, SumValue, ValueDrift
from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset
from evidently.tests import gte
from evidently.ui.workspace import Workspace
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.prepare import LABEL, add_derived_columns
from src.features.build import feature_frame
from src.models.evaluate import bootstrap_ci
from src.models.external_test import PSI_MODERATE, PSI_SIGNIFICANT, feature_availability, psi
from src.models.train import classification_metrics, regression_metrics
from src.monitoring.presentation import build_page
from src.serve.predictor import Predictor
from src.utils import (
    config_arg_parser,
    ensure_dir,
    get_logger,
    is_synthetic,
    load_config,
    write_json,
)

log = get_logger("monitor")

GROUP_PREFIX = (
    "group_"  # audit columns are copied, so a feature that is also an audit group keeps its NaNs
)
PROBA, FLAG, SCORE = "at_risk_probability", "flag", "predicted_score"
# Evidently DataDriftPreset default: the dataset counts as drifted when at least
# half of the columns drift. Documented default, not tuned on this data.
EVIDENTLY_DRIFT_SHARE = 0.5
# Confusion-matrix cells as 0/1 columns, so Evidently counts them natively (SumValue).
CM = {
    "cm_tp": "flagged, at risk (TP)",
    "cm_fp": "flagged, not at risk (FP)",
    "cm_fn": "missed, at risk (FN)",
    "cm_tn": "not flagged, not at risk (TN)",
}
SGT = ZoneInfo("Asia/Singapore")


def scored_frame(df: pd.DataFrame, predictor: Predictor, cfg: dict) -> pd.DataFrame:
    """Model features as the model sees them, plus target, predictions and audit groups."""
    out = feature_frame(df, predictor.features)
    scores = predictor.predict(df)
    out[PROBA] = scores[PROBA].to_numpy()
    out[FLAG] = scores["flag_for_support"].astype(int).to_numpy()
    out[SCORE] = scores[SCORE].to_numpy()
    if LABEL in df.columns:
        out[LABEL] = y = df[LABEL].astype(int).to_numpy()
        f = out[FLAG].to_numpy()
        for col, (truth, flag) in zip(CM, ((1, 1), (0, 1), (1, 0), (0, 0))):
            out[col] = ((y == truth) & (f == flag)).astype(int)
    for col in cfg["audit_groups"]:
        if col in df.columns:
            out[GROUP_PREFIX + col] = (
                df[col].astype(object).where(df[col].notna(), "missing").astype(str).to_numpy()
            )
    return out


def data_definition(
    predictor: Predictor, with_target: bool, group_cols: list[str]
) -> DataDefinition:
    """Column roles for Evidently. Group columns are categorical, never model inputs."""
    feats = predictor.features
    return DataDefinition(
        numerical_columns=feats["numeric"] + [PROBA, SCORE] + (list(CM) if with_target else []),
        categorical_columns=feats["categorical"]
        + list(group_cols)
        + ([LABEL, FLAG] if with_target else [FLAG]),
        classification=(
            [BinaryClassification(target=LABEL, prediction_probas=PROBA)] if with_target else None
        ),
    )


def get_project(cfg: dict):
    """Local Evidently workspace and the monitoring project inside it (created once)."""
    mon = cfg["monitoring"]
    ws = Workspace.create(mon["workspace"])
    found = ws.search_project(mon["project"])
    return ws, (found[0] if found else ws.create_project(mon["project"]))


def _save(snap, out_dir: Path, name: str, ws, project) -> dict:
    snap.save_html(str(out_dir / f"{name}.html"))
    snap.save_json(str(out_dir / f"{name}.json"))
    ws.add_run(project.id, snap, include_data=False)
    return snap.dict()


def _metric_value(snap_dict: dict, prefix: str):
    """Value of the first metric whose display name starts with `prefix`."""
    for m in snap_dict["metrics"]:
        if m["metric_name"].startswith(prefix):
            return m["value"]
    return None


def _extras(frame: pd.DataFrame, threshold: float) -> dict:
    """Metrics Evidently 0.7 does not compute: PR-AUC, balanced accuracy, macro F1."""
    y, proba = frame[LABEL], frame[PROBA]
    m = classification_metrics(y, proba, threshold)
    return {
        "pr_auc": m["pr_auc"],
        "recall": m["recall"],
        "precision": m["precision"],
        "fnr": 1 - m["recall"],
        "flag_rate": m["flag_rate"],
        "prevalence": float(y.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, frame[FLAG])),
        "macro_f1": float(f1_score(y, frame[FLAG], average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)) if y.nunique() > 1 else float("nan"),
        "brier": float(brier_score_loss(y, proba)),
    }


def _intervals(frame: pd.DataFrame, draws: int, seed: int) -> dict:
    """95% bootstrap intervals (the repo's bootstrap_ci) for the headline metrics."""
    y, proba, flag = frame[LABEL].to_numpy(), frame[PROBA].to_numpy(), frame[FLAG].to_numpy()
    fns = {
        "recall": (flag, lambda a, b: recall_score(a, b, zero_division=0)),
        "precision": (flag, lambda a, b: precision_score(a, b, zero_division=0)),
        "pr_auc": (proba, average_precision_score),
        "balanced_accuracy": (flag, balanced_accuracy_score),
        "macro_f1": (flag, lambda a, b: f1_score(a, b, average="macro", zero_division=0)),
    }
    return {k: list(bootstrap_ci(y, pred, fn, draws, seed)) for k, (pred, fn) in fns.items()}


def _calibration(frame: pd.DataFrame, cohort: str, bins: int) -> pd.DataFrame:
    """Reliability table: mean predicted risk against the observed at-risk share, per risk bin.

    Constant risk scores give a single bin; an empty cohort gives an empty table."""
    if frame[PROBA].nunique() > 1:
        binned = pd.qcut(frame[PROBA], bins, duplicates="drop")
    else:
        binned = pd.Series(0, index=frame.index)
    table = (
        frame.groupby(binned, observed=True)
        .agg(n=(LABEL, "size"), mean_predicted=(PROBA, "mean"), observed_rate=(LABEL, "mean"))
        .reset_index(drop=True)
    )
    return table.assign(cohort=cohort, bin=range(1, len(table) + 1))[
        ["cohort", "bin", "n", "mean_predicted", "observed_rate"]
    ]


def _metadata(
    cfg: dict,
    predictor: Predictor,
    n_raw25: int,
    n_ref: int,
    n_cur: int,
    n_features: int,
    n_structural: int,
) -> dict:
    """Model version and execution details shown in the Evaluation Overview section."""
    models = Path(cfg["paths"]["models_dir"])
    # Classifier, regressor and manifest (features, threshold) together identify the model.
    files = [
        models / "manifest.json",
        models / f"clf_{predictor.manifest['best_classifier']}.joblib",
        models / f"reg_{predictor.manifest['best_regressor']}.joblib",
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes() if path.exists() else b"missing:" + path.name.encode())
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    import evidently  # pylint: disable=import-outside-toplevel

    return {
        "model": predictor.manifest["best_classifier"],
        "model_version": digest.hexdigest()[:12],
        "model_files": [path.name for path in files],
        "model_trained_on": predictor.manifest.get("data_source"),
        "manifest_date": datetime.fromtimestamp(
            (models / "manifest.json").stat().st_mtime, SGT
        ).strftime("%Y-%m-%d"),
        "decision_threshold": predictor.threshold,
        "git_commit": commit,
        "evidently": evidently.__version__,
        "run_at": datetime.now(SGT).strftime("%Y-%m-%d %H:%M %Z"),
        "reference": f"PISA 2022 held-out test, {n_ref:,} students",
        "current": f"PISA 2025, {n_cur:,} students",
        "coverage_students": n_cur / n_raw25 if n_raw25 else float("nan"),
        "coverage_features": (
            (n_features - n_structural) / n_features if n_features else float("nan")
        ),
    }


def _fairness_table(
    frame: pd.DataFrame, group_cols: list[str], cohort: str, min_n: int
) -> pd.DataFrame:
    overall = frame.loc[frame[LABEL] == 1, FLAG].mean()
    rows = []
    for col in group_cols:
        for value, g in frame.groupby(col):
            pos, flagged = g[g[LABEL] == 1], g[g[FLAG] == 1]
            recall = pos[FLAG].mean() if len(pos) else np.nan
            rows.append(
                {
                    "cohort": cohort,
                    "attribute": col.removeprefix(GROUP_PREFIX),
                    "group": value,
                    "n": len(g),
                    "n_at_risk": len(pos),
                    "recall": recall,
                    "fnr": 1 - recall,
                    "recall_gap": recall - overall,  # negative = this group is caught less often
                    "precision": flagged[LABEL].mean() if len(flagged) else np.nan,
                    "n_flagged": len(flagged),
                    # recall is a share of at-risk students, precision a share of flagged
                    # students: each needs min_group_size of its own denominator
                    "sufficient": len(g) >= min_n and len(pos) >= min_n,
                    "precision_supported": len(flagged) >= min_n,
                }
            )
    return pd.DataFrame(rows)


def require_artifacts(cfg: dict) -> None:
    """Monitoring only reads what training produced; it never trains. Stop early if anything is missing."""
    processed = Path(cfg["paths"]["processed_dir"])
    need = [
        Path(cfg["paths"]["models_dir"]) / "manifest.json",
        processed / "train.parquet",
        processed / "test.parquet",
        Path(cfg["external_test"]["interim"]),
    ]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(
            "Monitoring needs the trained artifacts and never trains. Missing: "
            + ", ".join(missing)
            + "\nCopy them from the machine that trained the model. `make common` retrains, "
            "and its results can differ from the original run."
        )


def _fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _check(summary: dict, check: str) -> dict:
    """One configured check from summary.json (value, threshold, status, method)."""
    return next(c for c in summary["checks"] if c["check"] == check)


def _status(summary: dict, check: str) -> str:
    """' · PASS' or ' · FAIL' for a configured check in this run; '' for report-only checks."""
    found = [c for c in summary["checks"] if c["check"] == check and c["passed"] is not None]
    return f" · {found[0]['status']}" if found else ""


def _dashboard(project, summary: dict, cfg: dict) -> None:
    """Compact dashboard: four sections, each led by a KPI row whose title names the section.

    Evidently 0.7.23 layout limits shape it: panels are full or half width; a counter shows
    several values side by side only when they come from one run; colours, panel heights and
    tabs cannot be set. Comments explain metrics for at-risk identification and never state
    results; outcomes come from the values and the PASS/FAIL in titles of checked metrics.
    """
    # pylint: disable=import-outside-toplevel
    from evidently.sdk.panels import (
        PanelMetric,
        counter_panel,
    )

    run = summary["run_id"]
    target = cfg["tuning"]["recall_target"]
    warn = "SYNTHETIC DATA - not a result. " if summary["WARNING"] else ""
    board = project.dashboard
    board.clear_dashboard()

    def value(metric, tags, legend, **labels):
        return PanelMetric(metric=metric, metric_labels=labels, tags=[*tags, run], legend=legend)

    def counters(title, about, values, size="full"):
        board.add_panel(
            counter_panel(title, values, description=warn + about, size=size, aggregation="last")
        )

    cohort = ["cohort", "2025"]
    counters(
        f"Classification Quality · recall target {target:.0%}{_status(summary, 'recall_2025')}",
        "Recall: proportion of at-risk students flagged. Precision: proportion of flagged "
        "students who are at risk. FNR: proportion of at-risk students not flagged. "
        "Students evaluated: number with a known outcome. "
        f"Model {summary['metadata']['model_version']} · run {summary['metadata']['run_at']} · "
        f"git {summary['metadata']['git_commit']}.",
        [
            value("Recall", cohort, "Recall"),
            value("Precision", cohort, "Precision"),
            value("FNR", cohort, "False-Negative Rate (FNR)"),
            value("RowCount", cohort, "Students evaluated"),
        ],
    )
    cut = cfg["target"]["at_risk_threshold"]
    counters(
        f"At-risk students · maths score below {cut}",
        "Number of students below the cut score, how many the model correctly identifies and how "
        "many it misses. Recall = correctly identified / at risk.",
        [
            value("CategoryCount", cohort, "At risk", column=LABEL, value_type="count"),
            value("SumValue", cohort, "Correctly Identified", column="cm_tp"),
            value("SumValue", cohort, "Missed", column="cm_fn"),
        ],
        size="full",
    )
    drift_check = _status(summary, "drifted_feature_share_vs_2022_test")
    counters(
        f"Data Drift · {summary['monitored_features']} features monitored · limit "
        f"{_check(summary, 'drifted_feature_share_vs_2022_test')['threshold']:.0%}{drift_check}",
        "Proportion and number of student characteristics whose distribution differs from "
        "the reference cohort.",
        [
            value("DriftedColumnsCount", ["data_drift"], "Feature Drift Share", value_type="share"),
            value("DriftedColumnsCount", ["data_drift"], "Features Drifted", value_type="count"),
        ],
        size="half",
    )
    counters(
        f"Data Quality · {summary['missing_value_share']:.1%} of feature values missing",
        "Number of missing feature values in the current cohort, and proportion of students "
        "without a socio-economic index (ESCS).",
        [
            value(
                "DatasetMissingValueCount",
                ["data_quality"],
                "Missing Feature Values",
                value_type="count",
            ),
            value(
                "MissingValueCount",
                ["data_quality"],
                "Missing ESCS Rate",
                column="ESCS",
                value_type="share",
            ),
        ],
        size="half",
    )
    target_run = ["prediction_target_drift"]
    pred = _check(summary, "prediction_drift_vs_2022_test")
    counters(
        f"Prediction Drift · limit {pred['threshold']}{_status(summary, pred['check'])}",
        "Prediction Drift: how far the model's risk scores for the current cohort have moved "
        f"from the reference cohort, measured by {pred['method']} (0 = identical); fails at "
        "or above the limit. Students Flagged: number the model flags for support.",
        [
            value("ValueDrift", target_run, "Prediction Drift", column=PROBA),
            value("CategoryCount", target_run, "Students Flagged", column=FLAG, value_type="count"),
        ],
    )

    def cohort_name(source):
        return f"PISA {source[4:]}" if str(source).startswith("pisa") else str(source)

    shared = (
        "Flag rate: proportion of students the model flags. At-risk rate: proportion of "
        "students actually at risk."
    )
    for role, tag, source in (
        ("reference", "2022 test", summary["data_source_train"]),
        ("current", "2025", summary["data_source_current"]),
    ):
        counters(
            f"Target & Flag Rate Comparison · {cohort_name(source)} ({role})",
            shared,
            [
                value(
                    "CategoryCount", ["cohort", tag], "Flag rate", column=FLAG, value_type="share"
                ),
                value(
                    "CategoryCount",
                    ["cohort", tag],
                    "At-risk rate",
                    column=LABEL,
                    value_type="share",
                ),
            ],
            size="half",
        )


def check_passed(rule: str, value, threshold) -> bool:
    """PASS rule for a checked metric. "recall": passes at or above the target. "drift":
    Evidently detects drift when the score is >= its threshold, so it passes only below.
    Returns a plain bool: a numpy bool would be saved as the text "False" and read as true."""
    if value is None:
        return False
    if rule == "recall":
        return bool(float(value) >= float(threshold))
    return bool(float(value) < float(threshold))


def run_offline(cfg: dict) -> dict:
    require_artifacts(cfg)
    mon, ext = cfg["monitoring"], cfg["external_test"]
    processed = Path(cfg["paths"]["processed_dir"])
    out_dir = ensure_dir(mon["reports_dir"])
    predictor = Predictor(cfg["paths"]["models_dir"])
    threshold = predictor.threshold
    recall_target = cfg["tuning"][
        "recall_target"
    ]  # configurable; the decision threshold stays the manifest's

    train, test22 = pd.read_parquet(processed / "train.parquet"), pd.read_parquet(
        processed / "test.parquet"
    )
    raw25 = pd.read_parquet(ext["interim"])
    source25 = str(raw25["DATA_SOURCE"].iloc[0]) if "DATA_SOURCE" in raw25.columns else "unknown"
    synthetic = is_synthetic(predictor.manifest.get("data_source")) or is_synthetic(source25)
    # Same LABEL and cut score as training. The school context is then taken over the whole
    # cohort, as `make intervene` does, so both steps score identical inputs even when some
    # students have no test score.
    new = add_derived_columns(raw25, cfg)
    if "ESCS" in raw25.columns:
        school = cfg["ids"]["school"]
        new["SCH_MEAN_ESCS"] = new[school].map(raw25.groupby(school)["ESCS"].mean())

    # 2a schema: a question the 2025 survey did not ask (or mostly left blank) is a
    # structural change, not drift; it is reported here and kept out of the drift tests.
    avail = feature_availability(train, new, predictor.features)
    avail["structural"] = avail["imputed_entirely"] | (
        avail["missing_new_cycle"] > cfg["max_missing"]
    )
    avail.to_csv(out_dir / "feature_availability.csv", index=False)
    structural = avail.loc[avail["structural"], "feature"].tolist()
    drift_cols = [c for c in predictor.feature_names if c not in structural]

    psi_rows = [
        {
            "feature": c,
            "psi": psi(train[c], new[c], ext.get("psi_bins", 10)),
            "moderate_above": PSI_MODERATE,
            "significant_above": PSI_SIGNIFICANT,
        }
        for c in predictor.features["numeric"]
        if c in drift_cols and c in train.columns
    ]
    (
        pd.DataFrame(psi_rows, columns=["feature", "psi", "moderate_above", "significant_above"])
        .sort_values("psi", ascending=False)
        .to_csv(out_dir / "psi.csv", index=False)
    )

    ref, cur, ref_train = (scored_frame(d, predictor, cfg) for d in (test22, new, train))
    group_cols = [c for c in cur.columns if c.startswith(GROUP_PREFIX) and c in ref.columns]
    dd = data_definition(predictor, True, group_cols)
    ref_ds, cur_ds, train_ds = (
        Dataset.from_pandas(f[[c for c in cur.columns if c in f.columns]], data_definition=dd)
        for f in (ref, cur, ref_train)
    )
    ws, project = get_project(cfg)

    # Drift methods are Evidently's per-type defaults: with more than 1,000 rows,
    # normed Wasserstein distance for numeric and Jensen-Shannon distance for
    # categorical columns, both with threshold 0.1. Distance metrics, because a
    # p-value test at n = 6,551 flags even negligible shifts.
    # https://docs.evidentlyai.com/metrics/customize_data_drift
    reports = {
        "classification_quality": (
            Report(
                [
                    ClassificationPreset(probas_threshold=threshold),
                    Recall(probas_threshold=threshold, tests=[gte(recall_target)]),
                ]
            ),
            ref_ds,
        ),
        "data_quality": (Report([DataSummaryPreset(columns=predictor.feature_names)]), ref_ds),
        "data_drift": (Report([DataDriftPreset(columns=drift_cols)]), ref_ds),
        "data_drift_vs_train": (Report([DataDriftPreset(columns=drift_cols)]), train_ds),
        "prediction_target_drift": (
            Report(
                [
                    *(ValueDrift(column=c) for c in (PROBA, FLAG, LABEL, SCORE)),
                    CategoryCount(column=FLAG, category=1),  # flag rate
                    CategoryCount(column=LABEL, category=1),
                ]
            ),  # actual at-risk rate
            ref_ds,
        ),
    }
    # One id per execution on every run, so dashboard panels select this run only and
    # never mix in earlier executions (cohort runs share their assessment-year dates).
    run_id = "run-" + datetime.now(SGT).strftime("%Y%m%dT%H%M%S")
    tags = [run_id, *(["SYNTHETIC - not a result"] if synthetic else [])]
    results = {
        name: _save(
            rep.run(current_data=cur_ds, reference_data=reference, tags=[name, *tags]),
            out_dir,
            name,
            ws,
            project,
        )
        for name, (rep, reference) in reports.items()
    }

    # One run per cohort, dated by PISA assessment year (real cohort dates, not a timeline), so
    # native bar charts can set 2022 beside 2025. No reference: each run describes its cohort.
    cols = [c for c in cur.columns if c in ref.columns]
    for cohort, frame, year in (("2022 test", ref, 2022), ("2025", cur, 2025)):
        snap = Report(
            [
                Recall(probas_threshold=threshold),
                Precision(probas_threshold=threshold),
                FNR(probas_threshold=threshold),
                CategoryCount(column=FLAG, category=1),
                CategoryCount(column=LABEL, category=1),
                RowCount(),
                *(SumValue(column=c) for c in CM),
            ]
        ).run(
            current_data=Dataset.from_pandas(frame[cols], data_definition=dd),
            reference_data=None,
            timestamp=datetime(year, 1, 1, tzinfo=SGT),
            tags=["cohort", cohort, *tags],
        )
        _save(snap, out_dir, f"cohort_{year}", ws, project)

    # 4 fairness. Evidently 0.7.23 GroupBy returns the OVERALL value for classification
    # metrics (checked: groups with recall 1.0 and 0.0 both reported 0.5), so each group
    # is run on its own filtered rows and tagged with its size and sufficiency.
    min_n = cfg["min_group_size"]
    fair_dir = ensure_dir(out_dir / "fairness")
    for col in group_cols:
        for value in sorted(set(cur[col])):  # every 2025 group, including ones new in 2025
            r, c = ref.loc[ref[col] == value, cols], cur.loc[cur[col] == value, cols]
            ok = len(c) >= min_n and int(c[LABEL].sum()) >= min_n
            attr = col.removeprefix(GROUP_PREFIX)
            group_tags = [
                "fairness",
                *tags,
                f"{attr}={value}",
                f"n_2025={len(c)}",
                f"n_at_risk_2025={int(c[LABEL].sum())}",
                "sufficient" if ok else f"insufficient sample (students or at risk < {min_n})",
            ]
            # Same metrics on the same rows; the classification is named after the group so the
            # dashboard can chart several groups in one panel (the UI merges same-named series).
            name = f"{attr}={value}"
            dd_group = DataDefinition(
                numerical_columns=dd.numerical_columns,
                categorical_columns=dd.categorical_columns,
                classification=[
                    BinaryClassification(name=name, target=LABEL, prediction_probas=PROBA)
                ],
            )
            snap = Report(
                [
                    m(probas_threshold=threshold, classification_name=name)
                    for m in (Recall, FNR, Precision)
                ]
            ).run(
                current_data=Dataset.from_pandas(c, data_definition=dd_group),
                reference_data=(
                    Dataset.from_pandas(r, data_definition=dd_group) if len(r) else None
                ),
                tags=group_tags,
            )
            _save(snap, fair_dir, f"{attr}_{value}", ws, project)

    fairness = pd.concat(
        [
            _fairness_table(ref, group_cols, "2022 test", min_n),
            _fairness_table(cur, group_cols, "2025", min_n),
        ],
        ignore_index=True,
    )
    fairness.to_csv(out_dir / "fairness_groups.csv", index=False)

    q22, q25 = _extras(ref, threshold), _extras(cur, threshold)
    # Positive = the regressor over-predicts the cohort's scores (report only).
    score_col = cfg["target"]["score"]
    q22["mean_signed_error"] = float((ref[SCORE] - test22[score_col].to_numpy()).mean())
    q25["mean_signed_error"] = float((cur[SCORE] - new[score_col].to_numpy()).mean())
    # Signed errors can cancel out, so the score model's accuracy is reported as MAE and RMSE too.
    for q, actual, frame in ((q22, test22, ref), (q25, new, cur)):
        reg = regression_metrics(actual[score_col].to_numpy(), frame[SCORE].to_numpy())
        q["mae"], q["rmse"] = reg["mae"], reg["rmse"]
    draws, seed = cfg["evaluation"]["bootstrap_draws"], cfg["seed"]
    intervals = {"2022 test": _intervals(ref, draws, seed), "2025": _intervals(cur, draws, seed)}
    calibration = pd.concat(
        [
            _calibration(ref, "2022 test", mon.get("calibration_bins", 10)),
            _calibration(cur, "2025", mon.get("calibration_bins", 10)),
        ],
        ignore_index=True,
    )
    calibration.to_csv(out_dir / "calibration.csv", index=False)
    drift_share = (_metric_value(results["data_drift"], "DriftedColumnsCount") or {}).get("share")
    pred_drift = next(
        m
        for m in results["prediction_target_drift"]["metrics"]
        if m["config"].get("type", "").endswith("ValueDrift") and m["config"]["column"] == PROBA
    )
    checks = [
        {
            "check": "recall_2025",
            "value": q25["recall"],
            "threshold": recall_target,
            "passed": check_passed("recall", q25["recall"], recall_target),
            "source": "configs/config.yaml tuning.recall_target",
        },
        {
            "check": "drifted_feature_share_vs_2022_test",
            "value": drift_share,
            "threshold": EVIDENTLY_DRIFT_SHARE,
            "passed": check_passed("drift", drift_share, EVIDENTLY_DRIFT_SHARE),
            "source": "Evidently DataDriftPreset default drift_share",
        },
        {
            "check": "prediction_drift_vs_2022_test",
            "value": float(pred_drift["value"]),
            "threshold": float(pred_drift["config"]["threshold"]),
            "passed": check_passed("drift", pred_drift["value"], pred_drift["config"]["threshold"]),
            "source": f"Evidently ValueDrift default ({pred_drift['config']['method']})",
            "method": pred_drift["config"]["method"],
        },
        {
            "check": "structural_features",
            "value": len(structural),
            "threshold": None,
            "passed": None,
            "source": f"report only; structural = absent or missing share > max_missing ({cfg['max_missing']})",
        },
    ]
    for c in checks:
        c["status"] = {True: "PASS", False: "FAIL", None: "REPORT ONLY"}[c["passed"]]
        if c["passed"] is False:
            log.warning(
                "Check failed: %s = %s (threshold %s, source: %s)",
                c["check"],
                c["value"],
                c["threshold"],
                c["source"],
            )

    summary = {
        "WARNING": "SYNTHETIC DATA - not a result" if synthetic else None,
        "data_source_train": predictor.manifest.get("data_source"),
        "data_source_current": source25,
        "threshold": threshold,
        "n_2022_test": len(ref),
        "n_2025": len(cur),
        "checks": checks,
        "structural_features": structural,
        "drift_columns": drift_cols,
        "quality": {"2022 test": q22, "2025": q25},
        "intervals_95": intervals,
        "bootstrap_draws": draws,
        "calibration": {
            "bins": mon.get("calibration_bins", 10),
            "brier": {"2022 test": q22["brier"], "2025": q25["brier"]},
            "file": "calibration.csv",
            "top_bin_2025": next(
                iter(calibration[calibration["cohort"] == "2025"].tail(1).to_dict("records")), {}
            ),
        },
        "metadata": _metadata(
            cfg,
            predictor,
            len(raw25),
            len(ref),
            len(cur),
            len(predictor.feature_names),
            len(structural),
        ),
        "psi_top": pd.read_csv(out_dir / "psi.csv").head(5).to_dict(orient="records"),
        "run_id": run_id,
        "monitored_features": len(drift_cols),
        "missing_value_share": float(avail["missing_new_cycle"].mean()),
        "feature_drift": sorted(
            (
                (m["config"]["column"], float(m["value"]))
                for m in results["data_drift"]["metrics"]
                if m["config"].get("type", "").endswith("ValueDrift")
            ),
            key=lambda item: -item[1],
        ),
        "insufficient_groups": fairness.loc[
            ~fairness["sufficient"], ["cohort", "attribute", "group"]
        ].to_dict(orient="records"),
    }
    write_json(summary, out_dir / "summary.json")
    _dashboard(project, summary, cfg)
    build_page(out_dir, cfg)  # views the Evidently UI cannot draw
    log.info(
        "Recall %.3f -> %.3f | prevalence %.1f%% -> %.1f%% | drifted share %s | %d structural features",
        q22["recall"],
        q25["recall"],
        100 * q22["prevalence"],
        100 * q25["prevalence"],
        drift_share,
        len(structural),
    )
    if synthetic:
        log.warning("These numbers come from SYNTHETIC data and must not be reported.")
    return json.loads(json.dumps(summary, default=str))


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    if "monitoring" not in cfg:
        raise SystemExit("This config has no monitoring block; use configs/monitoring.yaml.")
    summary = run_offline(cfg)
    # Every report is saved by now; a non-zero exit lets a scheduler or CI see the failure.
    failed = [c["check"] for c in summary["checks"] if c["passed"] is False]
    if failed:
        raise SystemExit(
            f"{len(failed)} monitoring check(s) failed: {', '.join(failed)}. "
            f"All reports were saved to {cfg['monitoring']['reports_dir']}."
        )


if __name__ == "__main__":
    main()
