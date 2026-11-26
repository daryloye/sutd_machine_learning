"""Stage 5 - train, tune and select models for both tasks.

Task A (regression): predict the score named in the config (maths by default, science in the science track).
Task B (classification): flag students below the at-risk threshold.

Each model family is tuned with a random search under school-grouped
cross-validation on the training set, then scored once on the validation
set. The best model per task is chosen on validation, never on test.
No neural networks are used anywhere (course constraint).

Usage:
    python -m src.models.train --config configs/config.yaml
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_score, r2_score, recall_score,
                             root_mean_squared_error)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.data.prepare import LABEL
from src.features.build import feature_frame, make_preprocessor, select_features
from src.utils import config_arg_parser, ensure_dir, get_logger, load_config, set_seed, write_json

log = get_logger("train")

BASELINE_FEATURE = "ESCS"


# --------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------
def _pipe(pre, model) -> Pipeline:
    return Pipeline([("pre", clone(pre)), ("model", model)])


def regression_models(pre, escs_pre, seed: int) -> dict[str, tuple[Pipeline, dict]]:
    """Name -> (pipeline, random-search space). An empty space means no tuning."""
    models = {
        "dummy_mean": (_pipe(pre, DummyRegressor(strategy="mean")), {}),
        "ridge": (_pipe(pre, Ridge(random_state=seed)), {"model__alpha": loguniform(1e-2, 1e3)}),
        "lasso": (_pipe(pre, Lasso(random_state=seed, max_iter=10_000)), {"model__alpha": loguniform(1e-3, 1e1)}),
        "decision_tree": (_pipe(pre, DecisionTreeRegressor(random_state=seed)),
                          {"model__max_depth": randint(2, 12), "model__min_samples_leaf": randint(5, 100)}),
        "random_forest": (_pipe(pre, RandomForestRegressor(random_state=seed, n_jobs=1)),
                          {"model__n_estimators": randint(150, 500), "model__max_depth": randint(4, 20),
                           "model__min_samples_leaf": randint(2, 30), "model__max_features": [0.3, 0.5, "sqrt"]}),
        "gradient_boosting": (_pipe(pre, HistGradientBoostingRegressor(random_state=seed)),
                              {"model__learning_rate": loguniform(0.01, 0.3), "model__max_iter": randint(100, 600),
                               "model__max_leaf_nodes": randint(4, 48), "model__min_samples_leaf": randint(10, 80),
                               "model__l2_regularization": loguniform(1e-3, 10)}),
        "knn": (_pipe(pre, KNeighborsRegressor()),
                {"model__n_neighbors": randint(5, 80), "model__weights": ["uniform", "distance"]}),
    }
    if escs_pre is not None:
        models["escs_only"] = (_pipe(escs_pre, LinearRegression()), {})
    return models


def classification_models(pre, escs_pre, seed: int) -> dict[str, tuple[Pipeline, dict]]:
    """Name -> (pipeline, random-search space). Class weights handle the imbalance."""
    balanced = {"class_weight": "balanced"}
    models = {
        "dummy_prior": (_pipe(pre, DummyClassifier(strategy="prior")), {}),
        "logistic_regression": (_pipe(pre, LogisticRegression(max_iter=5000, random_state=seed, **balanced)),
                                {"model__C": loguniform(1e-3, 1e2)}),
        "decision_tree": (_pipe(pre, DecisionTreeClassifier(random_state=seed, **balanced)),
                          {"model__max_depth": randint(2, 10), "model__min_samples_leaf": randint(10, 150)}),
        "random_forest": (_pipe(pre, RandomForestClassifier(random_state=seed, n_jobs=1, **balanced)),
                          {"model__n_estimators": randint(150, 500), "model__max_depth": randint(3, 16),
                           "model__min_samples_leaf": randint(5, 60), "model__max_features": [0.3, 0.5, "sqrt"]}),
        "gradient_boosting": (_pipe(pre, HistGradientBoostingClassifier(random_state=seed, **balanced)),
                              {"model__learning_rate": loguniform(0.01, 0.3), "model__max_iter": randint(100, 500),
                               "model__max_leaf_nodes": randint(4, 32), "model__min_samples_leaf": randint(10, 80),
                               "model__l2_regularization": loguniform(1e-3, 10)}),
    }
    if escs_pre is not None:
        models["escs_only"] = (_pipe(escs_pre, LogisticRegression(max_iter=5000, **balanced)), {})
    return models


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "flag_rate": float(pred.mean()),
    }


def threshold_for_recall(y_true, proba, recall_target: float) -> float:
    """Highest probability cut-off whose recall still meets the target."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= recall_target)[0]  # recall[:-1] aligns with thresholds
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def fit_one(name, pipe, space, X, y, groups, scoring, cfg) -> tuple[Pipeline, dict, float | None, float]:
    """Tune (if a search space is given) and fit one model. Returns model, params, cv score, seconds."""
    start = time.perf_counter()
    if not space:
        pipe.fit(X, y)
        return pipe, {}, None, time.perf_counter() - start
    t = cfg["tuning"]
    search = RandomizedSearchCV(
        pipe, space, n_iter=t["n_iter"], scoring=scoring,
        cv=GroupKFold(n_splits=t["cv_folds"]), random_state=cfg["seed"],
        n_jobs=t["n_jobs"], refit=True,
    )
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_, float(search.best_score_), time.perf_counter() - start


def train_all(cfg: dict) -> dict:
    """Run both tasks end to end and write models, the manifest and the experiment log."""
    set_seed(cfg["seed"])
    seed = cfg["seed"]
    processed = Path(cfg["paths"]["processed_dir"])
    models_dir = ensure_dir(cfg["paths"]["models_dir"])
    reports_dir = ensure_dir(cfg["paths"]["reports_dir"])

    train = pd.read_parquet(processed / "train.parquet")
    val = pd.read_parquet(processed / "val.parquet")
    score, school = cfg["target"]["score"], cfg["ids"]["school"]

    features = select_features(train, cfg)
    log.info("Using %d numeric and %d categorical features", len(features["numeric"]), len(features["categorical"]))
    X_train, X_val = feature_frame(train, features), feature_frame(val, features)
    groups = train[school]

    pre = make_preprocessor(features["numeric"], features["categorical"])
    escs_pre = make_preprocessor([BASELINE_FEATURE], []) if BASELINE_FEATURE in features["numeric"] else None

    data_source = str(train["DATA_SOURCE"].iloc[0]) if "DATA_SOURCE" in train.columns else "unknown"
    runs, manifest = [], {"features": features, "seed": seed, "data_source": data_source,
                          "target": score, "at_risk_threshold_score": cfg["target"]["at_risk_threshold"]}

    def log_run(task, name, params, cv_score, seconds, val_metrics):
        runs.append({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "task": task,
                     "model": name, "seed": seed, "data_source": data_source, "cv_score": cv_score,
                     "fit_seconds": round(seconds, 1), "best_params": dict(params),
                     **{f"val_{k}": v for k, v in val_metrics.items()}})

    # ---- Task A: regression ------------------------------------------------
    best_reg, best_rmse = None, np.inf
    for name, (pipe, space) in regression_models(pre, escs_pre, seed).items():
        model, params, cv_score, secs = fit_one(name, pipe, space, X_train, train[score], groups,
                                                "neg_root_mean_squared_error", cfg)
        metrics = regression_metrics(val[score], model.predict(X_val))
        joblib.dump(model, models_dir / f"reg_{name}.joblib")
        log_run("regression", name, params, cv_score, secs, metrics)
        log.info("reg  %-20s val RMSE %.1f | MAE %.1f | R2 %.3f", name, metrics["rmse"], metrics["mae"], metrics["r2"])
        if metrics["rmse"] < best_rmse:
            best_reg, best_rmse = name, metrics["rmse"]
    manifest["best_regressor"] = best_reg

    # ---- Task B: classification --------------------------------------------
    y_train, y_val = train[LABEL], val[LABEL]
    recall_target = cfg["tuning"]["recall_target"]
    best_clf, best_ap, thresholds = None, -np.inf, {}
    for name, (pipe, space) in classification_models(pre, escs_pre, seed).items():
        model, params, cv_score, secs = fit_one(name, pipe, space, X_train, y_train, groups,
                                                "average_precision", cfg)
        proba = model.predict_proba(X_val)[:, 1]
        thresholds[name] = threshold_for_recall(y_val, proba, recall_target)
        metrics = classification_metrics(y_val, proba, thresholds[name])
        joblib.dump(model, models_dir / f"clf_{name}.joblib")
        log_run("classification", name, params, cv_score, secs, metrics)
        log.info("clf  %-20s val PR-AUC %.3f | precision %.3f | recall %.3f | F1 %.3f",
                 name, metrics["pr_auc"], metrics["precision"], metrics["recall"], metrics["f1"])
        if metrics["pr_auc"] > best_ap:
            best_clf, best_ap = name, metrics["pr_auc"]
    manifest["best_classifier"] = best_clf
    manifest["thresholds"] = thresholds
    manifest["recall_target"] = recall_target

    # ---- Ablation: best classifier without the sensitive attributes ----------
    sensitive = set(cfg["sensitive_features"])
    reduced = {k: [c for c in v if c not in sensitive] for k, v in features.items()}
    best_model = joblib.load(models_dir / f"clf_{best_clf}.joblib")
    if best_clf != "escs_only" and reduced != features:
        ablation = clone(best_model).set_params(pre=make_preprocessor(reduced["numeric"], reduced["categorical"]))
        ablation.fit(X_train, y_train)
        proba = ablation.predict_proba(X_val)[:, 1]
        manifest["ablation_threshold"] = threshold_for_recall(y_val, proba, recall_target)
        joblib.dump(ablation, models_dir / "clf_ablation_no_sensitive.joblib")
        log_run("classification", f"{best_clf}_no_sensitive", {}, None, 0.0,
                classification_metrics(y_val, proba, manifest["ablation_threshold"]))

    write_json(manifest, models_dir / "manifest.json")
    log_path = reports_dir / "experiments.csv"
    pd.DataFrame(runs).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    log.info("Best regressor: %s | best classifier: %s | data source: %s", best_reg, best_clf, data_source)
    return manifest


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    train_all(load_config(args.config))


if __name__ == "__main__":
    main()
