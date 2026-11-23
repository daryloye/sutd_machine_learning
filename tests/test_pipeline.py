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
