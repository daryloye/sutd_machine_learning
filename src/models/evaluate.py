"""Stage 6 - evaluate on the held-out test set and regenerate every figure.

Produces, under reports/:
    metrics.json                  headline numbers for the best models
    model_comparison.csv          every model on validation and test
    bias_audit.csv                error and classification rates per group
    failure_cases.csv             the largest errors in each direction
    pv_robustness.csv             best regressor re-fitted on other plausible values
    figures/*.png                 all figures used in the report

Usage:
    python -m src.models.evaluate --config configs/config.yaml
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import GroupKFold, learning_curve

from src.data.prepare import LABEL
from src.features.build import feature_frame
from src.models.train import classification_metrics, regression_metrics
from src.utils import config_arg_parser, ensure_dir, get_logger, is_synthetic, load_config, read_json, write_json

log = get_logger("evaluate")

BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def _save(fig, figures_dir: Path, name: str, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC DATA", fontsize=28, color="red", alpha=0.18,
                 ha="center", va="center", rotation=25)
    fig.tight_layout()
    fig.savefig(figures_dir / name)
    plt.close(fig)


# --------------------------------------------------------------------------
# Helper computations
# --------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, metric_fn, draws: int, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap interval for one metric."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    stats = [metric_fn(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(draws))]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def precision_recall_at_k(y_true, proba, fractions) -> pd.DataFrame:
    """If support goes to the top k% highest-risk students, how many are truly at risk?"""
    y_true, order = np.asarray(y_true), np.argsort(-np.asarray(proba))
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * len(y_true))))
        hits = y_true[order[:k]].sum()
        rows.append({"top_fraction": frac, "students_flagged": k,
                     "precision_at_k": hits / k, "recall_at_k": hits / max(1, y_true.sum())})
    return pd.DataFrame(rows)


def bias_audit(test: pd.DataFrame, pred_score, proba, threshold: float, cfg: dict) -> pd.DataFrame:
    """Per-group regression error and classification rates."""
    score = cfg["target"]["score"]
    frame = pd.DataFrame({
        "actual": test[score].to_numpy(), "pred": pred_score,
        "y": test[LABEL].to_numpy(), "flag": (np.asarray(proba) >= threshold).astype(int),
    })
    rows = []
    for attr in cfg["audit_groups"]:
        if attr not in test.columns:
            continue
        frame["group"] = test[attr].astype(object).where(test[attr].notna(), "missing").to_numpy()
        for value, g in frame.groupby("group"):
            if len(g) < cfg["min_group_size"]:
                continue
            pos, neg = g[g.y == 1], g[g.y == 0]
            rows.append({
                "attribute": attr, "group": value, "n": len(g),
                "mean_actual_score": g.actual.mean(),
                "mae": (g.pred - g.actual).abs().mean(),
                # negative = the model under-predicts this group on average
                "mean_signed_error": (g.pred - g.actual).mean(),
                "at_risk_rate": g.y.mean(),
                "flag_rate": g.flag.mean(),
                "recall": pos.flag.mean() if len(pos) else np.nan,
                "false_positive_rate": neg.flag.mean() if len(neg) else np.nan,
                "precision": g[g.flag == 1].y.mean() if g.flag.sum() else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_data_overview(df, cfg, figures_dir, synthetic) -> None:
    score, cut = cfg["target"]["score"], cfg["target"]["at_risk_threshold"]
    subject = cfg["target"].get("label", "Maths")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].hist(df[score], bins=40, color=BLUE, alpha=0.85)
    axes[0].axvline(cut, color=ORANGE, lw=1.5, label=f"at-risk threshold ({cut:.0f})")
    axes[0].set(xlabel=f"{subject} score", ylabel="Students", title=f"Distribution of {subject.lower()} scores")
    axes[0].legend(frameon=False)
    if "ESCS" in df.columns:
        d = df[["ESCS", score]].dropna()
        axes[1].scatter(d["ESCS"], d[score], s=4, alpha=0.25, color=BLUE)
        slope, intercept = np.polyfit(d["ESCS"], d[score], 1)
        xs = np.linspace(d["ESCS"].min(), d["ESCS"].max(), 50)
        axes[1].plot(xs, slope * xs + intercept, color=ORANGE, lw=2,
                     label=f"{slope:.0f} points per ESCS unit, r = {d.corr().iloc[0, 1]:.2f}")
        axes[1].set(xlabel="Socio-economic index (ESCS)", ylabel=f"{subject} score",
                    title="Score against socio-economic status")
        axes[1].legend(frameon=False)
    _save(fig, figures_dir, "01_data_overview.png", synthetic)


def fig_model_comparison(comparison, figures_dir, synthetic) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, task, metric, label in [(axes[0], "regression", "test_rmse", "Test RMSE (lower is better)"),
                                    (axes[1], "classification", "test_pr_auc", "Test PR-AUC (higher is better)")]:
        d = comparison[comparison.task == task].sort_values(metric, ascending=(task == "classification"))
        colours = [ORANGE if b else BLUE for b in d["selected"]]
        ax.barh(d["model"], d[metric], color=colours)
        for y, v in enumerate(d[metric]):
            ax.text(v, y, f" {v:.3g}", va="center", fontsize=8)
        ax.set(xlabel=label, title=f"{task.capitalize()} models (orange = selected on validation)")
        ax.grid(axis="y", visible=False)
    _save(fig, figures_dir, "02_model_comparison.png", synthetic)


def fig_regression_fit(y_true, y_pred, figures_dir, synthetic) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[0].scatter(y_true, y_pred, s=5, alpha=0.3, color=BLUE)
    axes[0].plot([lo, hi], [lo, hi], color=GREY, lw=1, ls="--")
    axes[0].set(xlabel="Actual score", ylabel="Predicted score", title="Predicted against actual (test)")
    axes[1].scatter(y_pred, y_pred - y_true, s=5, alpha=0.3, color=BLUE)
    axes[1].axhline(0, color=GREY, lw=1, ls="--")
    axes[1].set(xlabel="Predicted score", ylabel="Residual (predicted - actual)", title="Residuals (test)")
    _save(fig, figures_dir, "03_regression_fit.png", synthetic)


def fig_classification(y_true, probas: dict, best: str, at_k: pd.DataFrame, figures_dir, synthetic) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    base = float(np.mean(y_true))
    for name, proba in probas.items():
        p, r, _ = precision_recall_curve(y_true, proba)
        axes[0].plot(r, p, lw=2 if name == best else 1, color=ORANGE if name == best else GREY,
                     alpha=1 if name == best else 0.6, label=name if name in (best, "escs_only") else None)
    axes[0].axhline(base, color=BLUE, ls=":", lw=1, label=f"base rate {base:.2f}")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test)")
    axes[0].legend(frameon=False, fontsize=7)

    order = np.argsort(-probas[best])
    hits = np.cumsum(np.asarray(y_true)[order])
    ks = np.arange(1, len(order) + 1)
    axes[1].plot(ks / len(ks), hits / ks, color=ORANGE, label="precision")
    axes[1].plot(ks / len(ks), hits / max(1, hits[-1]), color=BLUE, label="recall")
    axes[1].set(xlabel="Share of students flagged (ranked by risk)", ylabel="Value",
                title=f"Precision and recall at top k ({best})", xlim=(0, 0.5))
    axes[1].legend(frameon=False)

    frac_pos, mean_pred = calibration_curve(y_true, probas[best], n_bins=8, strategy="quantile")
    axes[2].plot(mean_pred, frac_pos, marker="o", color=ORANGE)
    lim = max(mean_pred.max(), frac_pos.max()) * 1.05
    axes[2].plot([0, lim], [0, lim], color=GREY, ls="--", lw=1)
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed at-risk share",
                title="Calibration (class-weighted models over-predict)")
    _save(fig, figures_dir, "04_classification.png", synthetic)


def fig_learning_curve(model, X, y, groups, cfg, figures_dir, synthetic) -> None:
    sizes, train_scores, val_scores = learning_curve(
        clone(model), X, y, groups=groups, cv=GroupKFold(n_splits=cfg["tuning"]["cv_folds"]),
        train_sizes=np.linspace(0.15, 1.0, 6), scoring="neg_root_mean_squared_error",
        n_jobs=cfg["tuning"]["n_jobs"])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(sizes, -train_scores.mean(axis=1), marker="o", color=BLUE, label="training")
    ax.plot(sizes, -val_scores.mean(axis=1), marker="o", color=ORANGE, label="cross-validation")
    ax.set(xlabel="Training students", ylabel="RMSE", title="Learning curve, best regressor")
    ax.legend(frameon=False)
    _save(fig, figures_dir, "05_learning_curve.png", synthetic)


def fig_importance(imp: pd.DataFrame, title: str, name: str, figures_dir, synthetic) -> None:
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color=BLUE)
    ax.set(xlabel="Drop in score when the feature is shuffled", title=title)
    ax.grid(axis="y", visible=False)
    _save(fig, figures_dir, name, synthetic)


def fig_bias(audit: pd.DataFrame, figures_dir, synthetic) -> None:
    if audit.empty:
        return
    labels = audit["attribute"] + " = " + audit["group"].astype(str)
    fig, axes = plt.subplots(1, 3, figsize=(12, max(3, 0.28 * len(audit) + 1)), sharey=True)
    for ax, col, title in [(axes[0], "mean_signed_error", "Mean signed error (score points)"),
                           (axes[1], "recall", "Recall of at-risk students"),
                           (axes[2], "false_positive_rate", "False-positive rate")]:
        ax.barh(labels, audit[col], color=BLUE)
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set(title=title)
        ax.grid(axis="y", visible=False)
    _save(fig, figures_dir, "08_bias_audit.png", synthetic)


def fig_shap(model, X, figures_dir, synthetic) -> bool:
    """SHAP summary for tree and linear models. Skipped (returns False) for models SHAP cannot explain exactly."""
    try:
        import shap
        pre, est = model.named_steps["pre"], model.named_steps["model"]
        sample = X.sample(min(500, len(X)), random_state=0)
        Xt = pd.DataFrame(pre.transform(sample), columns=pre.get_feature_names_out())
        # shap.Explainer picks the exact tree or linear algorithm for the estimator.
        explainer = shap.Explainer(est, Xt)
        extra = {"check_additivity": False} if isinstance(explainer, shap.TreeExplainer) else {}
        values = explainer(Xt, **extra)
        shap.summary_plot(values, Xt, max_display=15, show=False)
        _save(plt.gcf(), figures_dir, "07_shap_summary.png", synthetic)
        return True
    except Exception as exc:  # e.g. k-NN, or an estimator SHAP does not support
        log.info("SHAP summary skipped (%s). Permutation importance is still reported.", type(exc).__name__)
        plt.close("all")
        return False


# --------------------------------------------------------------------------
# Main evaluation
# --------------------------------------------------------------------------
def evaluate(cfg: dict) -> dict:
    processed, models_dir = Path(cfg["paths"]["processed_dir"]), Path(cfg["paths"]["models_dir"])
    reports_dir, figures_dir = ensure_dir(cfg["paths"]["reports_dir"]), ensure_dir(cfg["paths"]["figures_dir"])
    manifest = read_json(models_dir / "manifest.json")
    features, seed = manifest["features"], cfg["seed"]
    score, school, ev = cfg["target"]["score"], cfg["ids"]["school"], cfg["evaluation"]
    synthetic = is_synthetic(manifest.get("data_source"))

    train, val, test = (pd.read_parquet(processed / f"{n}.parquet") for n in ("train", "val", "test"))
    X_train, X_val, X_test = (feature_frame(d, features) for d in (train, val, test))
    y_test, lab_test = test[score].to_numpy(), test[LABEL].to_numpy()

    # ---- every model on validation and test ---------------------------------
    rows, probas = [], {}
    for path in sorted(models_dir.glob("reg_*.joblib")):
        name, model = path.stem[4:], joblib.load(path)
        rows.append({"task": "regression", "model": name, "selected": name == manifest["best_regressor"],
                     **{f"val_{k}": v for k, v in regression_metrics(val[score], model.predict(X_val)).items()},
                     **{f"test_{k}": v for k, v in regression_metrics(y_test, model.predict(X_test)).items()}})
    for name, thr in manifest["thresholds"].items():
        model = joblib.load(models_dir / f"clf_{name}.joblib")
        probas[name] = model.predict_proba(X_test)[:, 1]
        rows.append({"task": "classification", "model": name, "selected": name == manifest["best_classifier"],
                     **{f"val_{k}": v for k, v in
                        classification_metrics(val[LABEL], model.predict_proba(X_val)[:, 1], thr).items()},
                     **{f"test_{k}": v for k, v in classification_metrics(lab_test, probas[name], thr).items()}})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    # ---- best models ----------------------------------------------------------
    best_reg = joblib.load(models_dir / f"reg_{manifest['best_regressor']}.joblib")
    best_clf_name = manifest["best_classifier"]
    best_clf = joblib.load(models_dir / f"clf_{best_clf_name}.joblib")
    threshold = manifest["thresholds"][best_clf_name]
    pred, proba = best_reg.predict(X_test), probas[best_clf_name]

    reg = regression_metrics(y_test, pred)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    reg["rmse_ci95"] = bootstrap_ci(y_test, pred, rmse, ev["bootstrap_draws"], seed)
    reg["mae_ci95"] = bootstrap_ci(y_test, pred, mae, ev["bootstrap_draws"], seed)
    clf = classification_metrics(lab_test, proba, threshold)
    tn, fp, fn, tp = confusion_matrix(lab_test, (proba >= threshold).astype(int), labels=[0, 1]).ravel()
    clf["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    at_k = precision_recall_at_k(lab_test, proba, ev["top_k_fractions"])

    # ---- ablation -------------------------------------------------------------
    ablation = None
    abl_path = models_dir / "clf_ablation_no_sensitive.joblib"
    if abl_path.exists():
        abl_proba = joblib.load(abl_path).predict_proba(X_test)[:, 1]
        ablation = classification_metrics(lab_test, abl_proba, manifest["ablation_threshold"])

    # ---- plausible-value robustness -------------------------------------------
    pv_rows = [{"target": score, **regression_metrics(y_test, pred)}]
    for pv in cfg["target"]["extra_pvs"]:
        if pv in train.columns:
            m = clone(best_reg).fit(X_train, train[pv])
            pv_rows.append({"target": pv, **regression_metrics(test[pv], m.predict(X_test))})
    pd.DataFrame(pv_rows).to_csv(reports_dir / "pv_robustness.csv", index=False)

    # ---- bias audit and failure cases -----------------------------------------
    audit = bias_audit(test, pred, proba, threshold, cfg)
    audit.to_csv(reports_dir / "bias_audit.csv", index=False)

    cases = test[[cfg["ids"]["student"], score] + [c for c in ("ESCS", "ESCS_QUARTILE") if c in test.columns]].copy()
    cases["predicted"] = pred
    cases["error"] = cases["predicted"] - cases[score]
    n = ev["n_failure_cases"]
    failures = pd.concat([cases.nsmallest(n, "error").assign(kind="under-predicted"),
                          cases.nlargest(n, "error").assign(kind="over-predicted")])
    failures.to_csv(reports_dir / "failure_cases.csv", index=False)

    # ---- importance -------------------------------------------------------------
    def importance(model, y, scoring) -> pd.DataFrame:
        result = permutation_importance(model, X_test, y, scoring=scoring, n_repeats=ev["permutation_repeats"],
                                        random_state=seed, n_jobs=cfg["tuning"]["n_jobs"])
        return (pd.DataFrame({"feature": X_test.columns, "importance": result.importances_mean,
                              "std": result.importances_std})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    imp_reg = importance(best_reg, y_test, "neg_root_mean_squared_error")
    imp_clf = importance(best_clf, lab_test, "average_precision")
    imp_reg.to_csv(reports_dir / "importance_regression.csv", index=False)
    imp_clf.to_csv(reports_dir / "importance_classification.csv", index=False)

    # ---- figures ------------------------------------------------------------------
    fig_data_overview(pd.concat([train, val, test]), cfg, figures_dir, synthetic)
    fig_model_comparison(comparison, figures_dir, synthetic)
    fig_regression_fit(y_test, pred, figures_dir, synthetic)
    fig_classification(lab_test, probas, best_clf_name, at_k, figures_dir, synthetic)
    fig_learning_curve(best_reg, X_train, train[score], train[school], cfg, figures_dir, synthetic)
    fig_importance(imp_reg, "Permutation importance, regression (RMSE)", "06a_importance_regression.png",
                   figures_dir, synthetic)
    fig_importance(imp_clf, "Permutation importance, at-risk (PR-AUC)", "06b_importance_classification.png",
                   figures_dir, synthetic)
    fig_shap(best_reg, X_test, figures_dir, synthetic)
    fig_bias(audit, figures_dir, synthetic)

    metrics = {
        "data_source": manifest.get("data_source"),
        "WARNING": "SYNTHETIC DATA - not a result" if synthetic else None,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "test_at_risk_rate": float(lab_test.mean()),
        "regression": {"model": manifest["best_regressor"], **reg},
        "classification": {"model": best_clf_name, "threshold": threshold, **clf,
                           "precision_recall_at_k": at_k.to_dict(orient="records")},
        "classification_without_sensitive_features": ablation,
    }
    write_json(metrics, reports_dir / "metrics.json")
    log.info("Regression  (%s): RMSE %.1f | MAE %.1f | R2 %.3f", manifest["best_regressor"],
             reg["rmse"], reg["mae"], reg["r2"])
    log.info("Classifier  (%s): PR-AUC %.3f | precision %.3f | recall %.3f | F1 %.3f", best_clf_name,
             clf["pr_auc"], clf["precision"], clf["recall"], clf["f1"])
    if synthetic:
        log.warning("These numbers come from SYNTHETIC data and must not be reported.")
    return metrics


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
