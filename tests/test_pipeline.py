"""End-to-end and unit tests. They run on synthetic data in a temporary folder.

    python -m pytest -q
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pyreadstat
import pytest

from src.data.extract import extract
from src.data.make_synthetic import make_synthetic
from src.data.prepare import LABEL, add_derived_columns, split_by_school
from src.data.validate import validate
from src.features.build import feature_frame, select_features
from src.models.evaluate import evaluate, precision_recall_at_k
from src.models.train import threshold_for_recall, train_all
from src.utils import load_config


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    """Project config pointed at a temporary folder, with a tiny search budget."""
    root = tmp_path_factory.mktemp("run")
    cfg = copy.deepcopy(load_config("configs/config.yaml"))
    cfg["paths"] = {
        "raw_student": str(root / "raw" / "stu.sav"), "raw_school": str(root / "raw" / "sch.sav"),
        "interim": str(root / "interim.parquet"), "processed_dir": str(root / "processed"),
        "models_dir": str(root / "models"), "reports_dir": str(root / "reports"),
        "figures_dir": str(root / "reports" / "figures"),
    }
    cfg["tuning"].update(n_iter=2, cv_folds=3, n_jobs=1)
    cfg["evaluation"].update(bootstrap_draws=50, permutation_repeats=1)
    return cfg


@pytest.fixture(scope="session")
def raw(cfg):
    return make_synthetic(cfg, n_students=1500, n_schools=40)


@pytest.fixture(scope="session")
def splits(cfg, raw):
    return split_by_school(add_derived_columns(raw, cfg), cfg)


@pytest.fixture(scope="session")
def trained(cfg, splits, tmp_path_factory):
    from pathlib import Path
    out = Path(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in zip(("train", "val", "test"), splits):
        part.to_parquet(out / f"{name}.parquet", index=False)
    return train_all(cfg)


# ---------------------------------------------------------------- data stages
def test_extract_filters_country_and_joins_school(cfg, raw, tmp_path):
    """extract.py keeps only the configured country and attaches school columns."""
    c = copy.deepcopy(cfg)
    school_cols = ["SCHSIZE", "STRATIO", "CLSIZE", "EDUSHORT", "STAFFSHORT", "SCHLTYPE"]
    ids = c["ids"]
    students = raw.drop(columns=school_cols + ["DATA_SOURCE"]).head(300).copy()
    foreign = students.head(50).copy()
    foreign[ids["country"]] = "MYS"
    foreign[ids["student"]] += 10_000_000
    schools = raw[[ids["country"], ids["school"], *school_cols]].drop_duplicates(ids["school"])
    c["paths"]["raw_student"], c["paths"]["raw_school"] = str(tmp_path / "stu.sav"), str(tmp_path / "sch.sav")
    pyreadstat.write_sav(pd.concat([students, foreign]), c["paths"]["raw_student"])
    pyreadstat.write_sav(schools, c["paths"]["raw_school"])

    out = extract(c)
    assert len(out) == 300
    assert set(out[ids["country"]]) == {c["country"]}
    assert "SCHSIZE" in out.columns and c["target"]["score"] in out.columns


def test_validation_passes_and_catches_duplicates(cfg, raw):
    assert validate(raw, cfg) == []
    broken = pd.concat([raw, raw.head(1)])
    assert any("duplicate" in e for e in validate(broken, cfg))


def test_no_school_in_two_splits(cfg, splits):
    """The grouped split must keep every school inside one set (no leakage)."""
    school = cfg["ids"]["school"]
    train, val, test = (set(s[school]) for s in splits)
    assert not (train & val) and not (train & test) and not (val & test)


def test_label_matches_threshold(cfg, splits):
    train = splits[0]
    expected = (train[cfg["target"]["score"]] < cfg["target"]["at_risk_threshold"]).astype(int)
    assert (train[LABEL] == expected).all()


# ---------------------------------------------------------------- features
def test_no_target_leakage_in_features(cfg, splits):
    """No plausible value or label may be selected as a model input."""
    feats = select_features(splits[0], cfg)
    used = set(feats["numeric"] + feats["categorical"])
    forbidden = {cfg["target"]["score"], *cfg["target"]["extra_pvs"], LABEL, "ESCS_QUARTILE"}
    assert not (used & forbidden)
    assert not any(c.startswith("PV") for c in used)


def test_high_missing_features_are_dropped(cfg, splits):
    feats = select_features(splits[0], cfg)
    assert "CURIOAGR" not in feats["numeric"]  # about 55% missing in the synthetic data


def test_feature_frame_is_type_stable():
    """1, 1.0 and "1" must all become the same category, as the API may send any of them."""
    feats = {"numeric": ["ESCS"], "categorical": ["IMMIG"]}
    X = feature_frame(pd.DataFrame({"ESCS": ["0.5", 1, None], "IMMIG": [1, 1.0, "1"]}), feats)
    assert X["IMMIG"].tolist() == ["1", "1", "1"]
    assert X["ESCS"].iloc[0] == 0.5 and np.isnan(X["ESCS"].iloc[2])
    assert list(feature_frame(pd.DataFrame({"OTHER": [3]}), feats).columns) == ["ESCS", "IMMIG"]


# ---------------------------------------------------------------- metrics
def test_threshold_reaches_recall_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(0.3 * y + rng.random(500) * 0.7, 0, 1)
    thr = threshold_for_recall(y, proba, 0.8)
    assert ((proba >= thr) & (y == 1)).sum() / y.sum() >= 0.8


def test_precision_at_k_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    out = precision_recall_at_k(y, np.linspace(1, 0, 10), [0.2])
    assert out.loc[0, "precision_at_k"] == 1.0 and out.loc[0, "recall_at_k"] == 1.0


# ---------------------------------------------------------------- training, evaluation, serving
def test_training_writes_models_and_beats_dummy(cfg, trained):
    from pathlib import Path
    models = Path(cfg["paths"]["models_dir"])
    assert (models / f"reg_{trained['best_regressor']}.joblib").exists()
    assert trained["best_regressor"] != "dummy_mean"
    assert trained["data_source"] == "synthetic"


def test_evaluation_outputs(cfg, trained):
    from pathlib import Path
    metrics = evaluate(cfg)
    reports = Path(cfg["paths"]["reports_dir"])
    assert metrics["regression"]["r2"] > 0
    assert metrics["WARNING"]  # synthetic runs must be stamped
    for name in ["metrics.json", "model_comparison.csv", "bias_audit.csv", "failure_cases.csv", "pv_robustness.csv"]:
        assert (reports / name).exists(), name
    assert len(list((reports / "figures").glob("*.png"))) >= 7


def test_api_predicts(cfg, trained, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("MODELS_DIR", cfg["paths"]["models_dir"])
    from src.serve.app import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        low = client.post("/predict", json={"features": {"ESCS": -2.5, "MATHEFF": -2, "ANXMAT": 2, "IMMIG": 1}})
        high = client.post("/predict", json={"features": {"ESCS": 2.0, "MATHEFF": 2, "ANXMAT": -2, "IMMIG": "1"}})
        assert low.status_code == 200 and high.status_code == 200
        assert low.json()["predicted_score"] < high.json()["predicted_score"]
        assert low.json()["at_risk_probability"] > high.json()["at_risk_probability"]
        assert client.post("/predict", json={"features": {"NOT_A_FEATURE": 1}}).status_code == 422


# ------------------------------------------------------- PISA 2025 extensions
def test_config_inheritance():
    science = load_config("configs/science_2025.yaml")
    maths = load_config("configs/config.yaml")
    assert science["target"]["score"] == "PV1SCIE" and science["cycle"] == 2025
    assert science["seed"] == maths["seed"] and science["features"] == maths["features"]
    assert science["paths"]["models_dir"] != maths["paths"]["models_dir"]


def test_psi_is_zero_for_same_data_and_grows_with_shift():
    from src.models.external_test import psi
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi(ref, ref) < 1e-9
    assert psi(ref, ref + 0.5) > psi(ref, ref + 0.1) > 0


def test_external_test_on_later_cycle(cfg, trained):
    import json
    from pathlib import Path
    from src.models.external_test import run_external_test
    later = make_synthetic(cfg, n_students=1200, n_schools=30, later_cycle=True)
    assert later["ANXMAT"].isna().all() and "PV1SCIE" in later.columns
    ext_dir = Path(cfg["paths"]["reports_dir"]).parent / "external"
    cfg = copy.deepcopy(cfg)
    cfg["external_test"].update(interim=str(ext_dir / "later.parquet"), reports_dir=str(ext_dir / "reports"))
    ext_dir.mkdir(parents=True, exist_ok=True)
    later.to_parquet(cfg["external_test"]["interim"], index=False)
    if not (Path(cfg["paths"]["processed_dir"]) / "test.parquet").exists():
        pytest.skip("needs the trained fixture's processed files")
    metrics = run_external_test(cfg)
    out = Path(cfg["external_test"]["reports_dir"])
    for name in ["metrics.json", "psi.csv", "feature_availability.csv", "bias_audit.csv", "comparison.csv"]:
        assert (out / name).exists(), name
    assert (out / "figures" / "09_external_2025.png").exists()
    assert metrics["WARNING"]
    if "ANXMAT" in trained["features"]["numeric"]:
        assert "ANXMAT" in metrics["features_missing_in_2025"]
    # the frozen models must not be refitted: thresholds come from the 2022 manifest
    assert metrics["results"]["best, 2025"]["threshold"] == trained["thresholds"][trained["best_classifier"]]


def test_offline_monitor_writes_reports(cfg, trained, tmp_path):
    import json
    from pathlib import Path
    from src.monitoring.monitor import run_offline
    if not (Path(cfg["paths"]["processed_dir"]) / "test.parquet").exists():
        pytest.skip("needs the trained fixture's processed files")
    cfg = copy.deepcopy(cfg)
    later = make_synthetic(cfg, n_students=1200, n_schools=30, later_cycle=True)
    later.to_parquet(tmp_path / "later.parquet", index=False)
    cfg["external_test"]["interim"] = str(tmp_path / "later.parquet")
    cfg["monitoring"] = {
        "reports_dir": str(tmp_path / "mon"), "workspace": str(tmp_path / "ws"),
        "project": "t", "prediction_drift_threshold": 0.2,
    }
    summary = run_offline(cfg)
    out = tmp_path / "mon"
    for name in ["classification_quality", "data_quality", "data_drift", "data_drift_vs_train",
                 "prediction_target_drift"]:
        assert (out / f"{name}.html").exists() and (out / f"{name}.json").exists(), name
    assert list((out / "fairness").glob("ST004D01T_*.html"))  # one report per group, run on its own rows
    for name in ["summary.json", "feature_availability.csv", "psi.csv", "fairness_groups.csv"]:
        assert (out / name).exists(), name
    assert summary["WARNING"]  # synthetic runs must be stamped
    recall = next(c for c in summary["checks"] if c["check"] == "recall_2025")
    assert recall["threshold"] == trained.get("recall_target", cfg["tuning"]["recall_target"])
    drift_report = json.loads((out / "prediction_target_drift.json").read_text())
    probability_drift = next(
        m for m in drift_report["metrics"]
        if m["config"].get("column") == "at_risk_probability"
    )
    assert probability_drift["config"]["threshold"] == 0.2
    drift_check = next(c for c in summary["checks"] if c["check"] == "prediction_drift_vs_2022_test")
    assert drift_check["threshold"] == 0.2
    # a question the later survey did not ask is structural and excluded from drift
    if "ANXMAT" in trained["features"]["numeric"]:
        assert "ANXMAT" in summary["structural_features"] and "ANXMAT" not in summary["drift_columns"]
    assert json.loads((out / "summary.json").read_text())["checks"]
    # detailed report: cohort runs, calibration, intervals, statuses, run metadata
    for name in ["cohort_2022.html", "cohort_2025.html", "calibration.csv"]:
        assert (out / name).exists(), name
    assert {c["status"] for c in summary["checks"]} <= {"PASS", "FAIL", "REPORT ONLY"}
    low, high = summary["intervals_95"]["2025"]["recall"]
    assert low <= summary["quality"]["2025"]["recall"] <= high
    assert summary["metadata"]["decision_threshold"] == trained["thresholds"][trained["best_classifier"]]
    assert len(summary["metadata"]["model_files"]) == 3  # manifest, classifier, regressor
    page = (out / "monitoring_dashboard.html").read_text()  # companion views Evidently cannot draw
    for section in ("Confusion matrix", "Supplementary metrics", "Score reliability",
                    "Feature drift by statistical method", "Difference from Overall Recall",
                    "Between-group recall gap"):
        assert section in page, section
    assert set(pd.read_csv(out / "calibration.csv")["cohort"]) == {"2022 test", "2025"}
    fair = pd.read_csv(out / "fairness_groups.csv")
    assert {"recall_gap", "precision", "n_at_risk"} <= set(fair.columns)
    # immigrant background is a model feature, so it gets its own card with its own labels
    if "IMMIG" in set(fair.loc[fair["cohort"] == "2025", "attribute"]):
        card = page.split("<h3>Immigrant background</h3>")[1].split('<div class="card')[0]
        assert "Female" not in card and ("Native" in card or "generation" in card)
    # the score model's accuracy: errors that cancel in the mean still show in MAE and RMSE
    for cohort in ("2022 test", "2025"):
        q = summary["quality"][cohort]
        assert 0 <= q["mae"] <= q["rmse"] and abs(q["mean_signed_error"]) <= q["mae"] + 1e-9
    assert "Score MAE (points)" in page and "Score RMSE (points)" in page
    # each cohort's MAE matches the frozen model's own predictions, so swapped cohorts would fail
    from src.models.train import regression_metrics
    from src.serve.predictor import Predictor
    model, score = Predictor(cfg["paths"]["models_dir"]), cfg["target"]["score"]
    test22 = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "test.parquet")
    expected = regression_metrics(test22[score], model.predict(test22)["predicted_score"])
    assert summary["quality"]["2022 test"]["mae"] == pytest.approx(expected["mae"])
    assert summary["quality"]["2022 test"]["rmse"] == pytest.approx(expected["rmse"])
    # confusion-matrix cells cover every evaluated student exactly once
    cells = [m["value"] for m in json.loads((out / "cohort_2025.json").read_text())["metrics"]
             if m["metric_name"].startswith("SumValue(column=cm_")]
    assert len(cells) == 4 and sum(cells) == summary["n_2025"]
    # each cell matches the summary rates, so swapped cells would fail
    q, n = summary["quality"]["2025"], summary["n_2025"]
    tp, fp, fn, tn = cells  # cm_tp, cm_fp, cm_fn, cm_tn
    assert tp + fn == round(q["prevalence"] * n) and tp + fp == round(q["flag_rate"] * n)
    assert tp == round(q["recall"] * (tp + fn)) and tn == n - tp - fp - fn
    # statuses follow the rule, and every dashboard selector is pinned to this execution
    # every status follows its rule on the unrounded value and the configured threshold
    rules = {"recall_2025": lambda v, t: v >= t,
             "drifted_feature_share_vs_2022_test": lambda v, t: v < t,
             "prediction_drift_vs_2022_test": lambda v, t: v < t}  # Evidently: drift when >= threshold
    checked = [c for c in summary["checks"] if c["check"] in rules]
    assert len(checked) == 3
    for c in checked:
        assert c["status"] == ("PASS" if rules[c["check"]](c["value"], c["threshold"]) else "FAIL"), c
    saved = json.loads((out / "summary.json").read_text())["checks"]
    assert all(isinstance(c["passed"], bool) for c in saved if c["check"] in rules)  # not "False"
    from src.monitoring.monitor import get_project
    _, project = get_project(cfg)
    selectors = [v for panel in project.dashboard.model().panels for v in panel.values]
    assert selectors and all(summary["run_id"] in v.tags for v in selectors)


def test_prediction_log_writes_jsonl(cfg, trained, monkeypatch, tmp_path):
    import json
    from fastapi.testclient import TestClient
    log_file = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("MODELS_DIR", cfg["paths"]["models_dir"])
    monkeypatch.setenv("PREDICTION_LOG", str(log_file))
    from src.serve.app import app
    with TestClient(app) as client:
        r = client.post("/predict", json={"features": {"ESCS": -1.0}, "student_id": "b00:2022:1"})
        assert r.status_code == 200
    lines = log_file.read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    # the log keeps the unrounded probability, so it agrees with the flag at the threshold
    assert row["student_id"] == "b00:2022:1" and round(row["at_risk_probability"], 4) == r.json()["at_risk_probability"]
    assert "student_id" not in row["features"]
    # an unwritable log must not cost the caller their prediction
    monkeypatch.setenv("PREDICTION_LOG", str(log_file / "not_a_dir" / "x.jsonl"))
    with TestClient(app) as client:
        assert client.post("/predict", json={"features": {"ESCS": -1.0}}).status_code == 200


def test_intervention_uses_no_outcomes(cfg, trained, tmp_path):
    from src.monitoring.intervene import flag_students, outcome_columns
    from src.serve.predictor import Predictor
    later = make_synthetic(cfg, n_students=400, n_schools=10, later_cycle=True)
    predictor = Predictor(cfg["paths"]["models_dir"])
    flagged = flag_students(later, predictor, cfg)
    assert len(flagged) == len(later) and flagged["risk_rank"].tolist() == list(range(1, len(later) + 1))
    assert not outcome_columns(flagged.columns, cfg) and LABEL not in flagged  # no scores in the output
    assert (flagged["flag_for_support"] == (flagged["at_risk_probability"] >= predictor.threshold)).all()
    # the flags cannot depend on outcomes: scrambling every test score changes nothing
    scrambled = later.copy()
    for col in outcome_columns(later.columns, cfg):
        scrambled[col] = scrambled[col].sample(frac=1, random_state=0).to_numpy()
    assert flag_students(scrambled, predictor, cfg).equals(flagged)
    # nobody is dropped for a missing score: results are not known yet at intervention time
    later.loc[:9, cfg["target"]["score"]] = np.nan
    assert len(flag_students(later, predictor, cfg)) == len(later)
    # an audit-only column that cannot be computed must not stop the flags
    assert len(flag_students(later.assign(ESCS=np.nan), predictor, cfg)) == len(later)
    # a synthetic model scoring a real-looking cohort is still stamped synthetic
    from src.monitoring.intervene import run_intervention
    run_cfg = copy.deepcopy(cfg)
    later.assign(DATA_SOURCE="pisa2025").to_parquet(tmp_path / "cohort.parquet", index=False)
    run_cfg["external_test"]["interim"] = str(tmp_path / "cohort.parquet")
    run_cfg["intervention"] = {"reports_dir": str(tmp_path / "intervention")}
    assert run_intervention(run_cfg)["WARNING"]


def test_monitor_helpers_on_known_numbers():
    from src.monitoring.monitor import FLAG, GROUP_PREFIX, PROBA, _calibration, _fairness_table
    # group a: 2 at risk, both flagged; group b: 2 at risk, none flagged -> overall recall 0.5
    frame = pd.DataFrame({GROUP_PREFIX + "G": ["a"] * 4 + ["b"] * 4,
                          LABEL: [1, 1, 0, 0, 1, 1, 0, 0], FLAG: [1, 1, 1, 0, 0, 0, 0, 0],
                          PROBA: [0.9, 0.8, 0.7, 0.1, 0.4, 0.3, 0.2, 0.1]})
    table = _fairness_table(frame, [GROUP_PREFIX + "G"], "x", min_n=4).set_index("group")
    assert table.loc["a", "recall"] == 1.0 and table.loc["b", "recall"] == 0.0
    assert table.loc["a", "recall_gap"] == 0.5 and table.loc["b", "recall_gap"] == -0.5  # sign: below cohort < 0
    assert table.loc["a", "precision"] == 2 / 3 and table.loc["a", "n_at_risk"] == 2
    calib = _calibration(frame, "x", bins=2)  # lower half: 0.1, 0.1, 0.2, 0.3 -> 1 at risk of 4
    assert calib["n"].tolist() == [4, 4] and calib["observed_rate"].tolist() == [0.25, 0.75]
    assert len(_calibration(frame.assign(**{PROBA: 0.5}), "x", bins=10)) == 1  # constant scores
    # 4 students but only 2 at risk: not enough for recall when min_group_size is 3
    small = _fairness_table(frame, [GROUP_PREFIX + "G"], "x", min_n=3).set_index("group")
    assert not small.loc["a", "sufficient"] and small.loc["a", "n_flagged"] == 3
    assert small.loc["a", "precision_supported"] and not small.loc["b", "precision_supported"]


def test_check_pass_rules_at_threshold_boundaries():
    import numpy as np
    from src.monitoring.monitor import check_passed
    # recall passes at or above its target; drift passes only below (Evidently: drift at >= threshold)
    assert [check_passed("recall", v, 0.8) for v in (0.79, 0.8, 0.81)] == [False, True, True]
    assert [check_passed("drift", v, 0.5) for v in (0.49, 0.5, 0.51)] == [True, False, False]
    assert [check_passed("drift", v, 0.1) for v in (0.09, 0.1, 0.15419)] == [True, False, False]
    assert check_passed("drift", None, 0.5) is False  # missing value never passes
    assert type(check_passed("recall", np.float64(0.9), 0.8)) is bool  # never a numpy bool


def test_monitor_exits_nonzero_when_a_check_fails(monkeypatch):
    import sys
    from src.monitoring import monitor
    monkeypatch.setattr(sys, "argv", ["monitor", "--config", "configs/monitoring.yaml"])

    def run(passed):
        monkeypatch.setattr(monitor, "run_offline", lambda cfg: {"checks": [
            {"check": "recall_2025", "passed": passed},
            {"check": "structural_features", "passed": None}]})  # report-only never fails
        monitor.main()

    run(True)  # all checks pass: normal return, exit code 0
    with pytest.raises(SystemExit) as failed:
        run(False)
    assert "recall_2025" in str(failed.value.code)  # a message, which Python exits with as code 1
