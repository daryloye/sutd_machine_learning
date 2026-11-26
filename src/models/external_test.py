"""Stage 6b - out-of-time test on PISA 2025 Singapore.

The models trained on PISA 2022 are loaded FROZEN (no refitting, same
features, same decision threshold) and scored on a new cohort tested three
years later. This is the closest thing to real deployment: a school would
train once and then score next year's students.

Produces, under reports/external_2025/:
    metrics.json                 2022 test vs 2025 for the best models and the ESCS-only baselines
    feature_availability.csv     which model features were asked in 2025, and how often missing
    psi.csv                      population stability index per numeric feature, 2022 train vs 2025
    bias_audit.csv               per-group error and classification rates on 2025
    figures/09_external_2025.png

Usage:
    python -m src.models.external_test --config configs/config.yaml
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.prepare import LABEL, add_derived_columns
from src.features.build import feature_frame
from src.models.evaluate import BLUE, GREY, ORANGE, _save, bias_audit, precision_recall_at_k
from src.models.train import classification_metrics, regression_metrics
from src.utils import config_arg_parser, ensure_dir, get_logger, is_synthetic, load_config, read_json, write_json

log = get_logger("external_test")

PSI_MODERATE, PSI_SIGNIFICANT = 0.1, 0.2  # common rule-of-thumb cut-offs


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index of `current` against `reference`.

    Bins are the reference deciles. 0 means identical distributions; values
    above about 0.2 are usually read as a significant shift. Returns NaN if
    either side has no observed values.
    """
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / len(cur)
    ref_share, cur_share = np.clip(ref_share, 1e-6, None), np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def feature_availability(train: pd.DataFrame, new: pd.DataFrame, features: dict) -> pd.DataFrame:
    """Missing share of every model feature in the training data and in the new cycle."""
    rows = []
    for col in features["numeric"] + features["categorical"]:
        in_new = col in new.columns
        rows.append({
            "feature": col,
            "kind": "numeric" if col in features["numeric"] else "categorical",
            "missing_2022_train": float(train[col].isna().mean()) if col in train.columns else 1.0,
            "present_in_new_cycle": in_new,
            "missing_new_cycle": float(new[col].isna().mean()) if in_new else 1.0,
        })
    out = pd.DataFrame(rows)
    # Entirely missing in the new cycle: the model falls back to the training median for it.
    out["imputed_entirely"] = out["missing_new_cycle"] >= 0.999
    return out.sort_values("missing_new_cycle", ascending=False).reset_index(drop=True)


def score_cohort(models_dir: Path, manifest: dict, X: pd.DataFrame, df: pd.DataFrame, cfg: dict,
                 reg_name: str, clf_name: str) -> dict:
    """Regression and classification metrics for one frozen model pair on one cohort."""
    score = cfg["target"]["score"]
    reg = joblib.load(models_dir / f"reg_{reg_name}.joblib")
    clf = joblib.load(models_dir / f"clf_{clf_name}.joblib")
    threshold = manifest["thresholds"][clf_name]
    pred, proba = reg.predict(X), clf.predict_proba(X)[:, 1]
    reg_m = regression_metrics(df[score], pred)
    reg_m["mean_signed_error"] = float(np.mean(pred - df[score].to_numpy()))
    clf_m = classification_metrics(df[LABEL], proba, threshold)
    at_k = precision_recall_at_k(df[LABEL], proba, cfg["evaluation"]["top_k_fractions"])
    return {"regressor": reg_name, "classifier": clf_name, "threshold": threshold,
            "regression": reg_m, "classification": clf_m,
            "precision_recall_at_k": at_k.to_dict(orient="records"),
            "_pred": pred, "_proba": proba}


def fig_external(summary: pd.DataFrame, drift: pd.DataFrame, figures_dir: Path, synthetic: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    metrics = ["recall", "precision", "pr_auc"]
    x = np.arange(len(metrics))
    width = 0.2
    styles = [("best, 2022 test", BLUE, 1.0), ("best, 2025", BLUE, 0.45),
              ("ESCS only, 2022 test", ORANGE, 1.0), ("ESCS only, 2025", ORANGE, 0.45)]
    for i, (label, colour, alpha) in enumerate(styles):
        row = summary[summary["label"] == label]
        if row.empty:
            continue
        axes[0].bar(x + (i - 1.5) * width, row[metrics].to_numpy()[0], width, color=colour, alpha=alpha, label=label)
    axes[0].set_xticks(x, ["Recall", "Precision", "PR-AUC"])
    axes[0].set(ylim=(0, 1), title="At-risk flag: 2022 test vs 2025, frozen models")
    axes[0].legend(frameon=False, fontsize=7)

    top = drift.dropna(subset=["psi"]).nlargest(10, "psi").iloc[::-1]
    colours = [ORANGE if v > PSI_SIGNIFICANT else (GREY if v > PSI_MODERATE else BLUE) for v in top["psi"]]
    axes[1].barh(top["feature"], top["psi"], color=colours)
    for cut in (PSI_MODERATE, PSI_SIGNIFICANT):
        axes[1].axvline(cut, color=GREY, ls="--", lw=1)
    axes[1].set(xlabel="Population stability index", title="Largest feature shifts, 2022 train to 2025")
    _save(fig, figures_dir, "09_external_2025.png", synthetic)


def run_external_test(cfg: dict) -> dict:
    ext = cfg["external_test"]
    processed, models_dir = Path(cfg["paths"]["processed_dir"]), Path(cfg["paths"]["models_dir"])
    out_dir = ensure_dir(ext["reports_dir"])
    figures_dir = ensure_dir(out_dir / "figures")
    manifest = read_json(models_dir / "manifest.json")
    features = manifest["features"]

    train = pd.read_parquet(processed / "train.parquet")
    test22 = pd.read_parquet(processed / "test.parquet")
    raw25 = pd.read_parquet(ext["interim"])
    source25 = str(raw25["DATA_SOURCE"].iloc[0]) if "DATA_SOURCE" in raw25.columns else "unknown"
    synthetic = is_synthetic(manifest.get("data_source")) or is_synthetic(source25)
    # Same derived columns and the SAME at-risk cut score as in training.
    new = add_derived_columns(raw25, cfg)
    log.info("2025 cohort: %d students in %d schools, at-risk rate %.1f%% (2022 test: %.1f%%)",
             len(new), new[cfg["ids"]["school"]].nunique(), 100 * new[LABEL].mean(), 100 * test22[LABEL].mean())

    availability = feature_availability(train, new, features)
    availability.to_csv(out_dir / "feature_availability.csv", index=False)
    gone = availability.loc[availability["imputed_entirely"], "feature"].tolist()
    if gone:
        log.warning("Features with no 2025 data (imputed with the 2022 training median): %s", gone)

    drift = pd.DataFrame([{"feature": c, "psi": psi(train[c], new[c], ext.get("psi_bins", 10)),
                           "mean_2022_train": train[c].mean(), "mean_2025": new[c].mean()}
                          for c in features["numeric"] if c in train.columns and c in new.columns])
    drift = drift.sort_values("psi", ascending=False).reset_index(drop=True)
    drift.to_csv(out_dir / "psi.csv", index=False)

    X22, X25 = feature_frame(test22, features), feature_frame(new, features)
    pairs = {"best": (manifest["best_regressor"], manifest["best_classifier"])}
    if (models_dir / "reg_escs_only.joblib").exists() and "escs_only" in manifest["thresholds"]:
        pairs["ESCS only"] = ("escs_only", "escs_only")

    results, rows = {}, []
    for name, (reg_name, clf_name) in pairs.items():
        for cohort, X, df in (("2022 test", X22, test22), ("2025", X25, new)):
            r = score_cohort(models_dir, manifest, X, df, cfg, reg_name, clf_name)
            if name == "best" and cohort == "2025":
                audit = bias_audit(new, r["_pred"], r["_proba"], r["threshold"], cfg)
                audit.to_csv(out_dir / "bias_audit.csv", index=False)
            results[f"{name}, {cohort}"] = {k: v for k, v in r.items() if not k.startswith("_")}
            rows.append({"label": f"{name}, {cohort}", **r["regression"],
                         **{k: r["classification"][k] for k in ("recall", "precision", "f1", "pr_auc")}})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "comparison.csv", index=False)
    fig_external(summary, drift, figures_dir, synthetic)

    best22, best25 = results["best, 2022 test"], results["best, 2025"]
    recall_target = manifest.get("recall_target", cfg["tuning"]["recall_target"])
    metrics = {
        "data_source_train": manifest.get("data_source"), "data_source_external": source25,
        "WARNING": "SYNTHETIC DATA - not a result" if synthetic else None,
        "n_2025": len(new), "at_risk_rate_2025": float(new[LABEL].mean()),
        "at_risk_rate_2022_test": float(test22[LABEL].mean()),
        "features_missing_in_2025": gone,
        "features_psi_above_0_2": drift.loc[drift["psi"] > PSI_SIGNIFICANT, "feature"].tolist(),
        "recall_target": recall_target,
        "recall_target_met_2025": bool(best25["classification"]["recall"] >= recall_target),
        "rmse_change": best25["regression"]["rmse"] - best22["regression"]["rmse"],
        "results": results,
    }
    write_json(metrics, out_dir / "metrics.json")
    log.info("Best model  RMSE %.1f -> %.1f | recall %.3f -> %.3f | PR-AUC %.3f -> %.3f",
             best22["regression"]["rmse"], best25["regression"]["rmse"],
             best22["classification"]["recall"], best25["classification"]["recall"],
             best22["classification"]["pr_auc"], best25["classification"]["pr_auc"])
    log.info("Mean signed error on 2025: %+.1f points (negative = model under-predicts the new cohort)",
             best25["regression"]["mean_signed_error"])
    if not metrics["recall_target_met_2025"]:
        log.warning("Recall on 2025 is below the %.0f%% target: by the monitoring rule, this triggers a retrain.",
                    100 * recall_target)
    if synthetic:
        log.warning("These numbers come from SYNTHETIC data and must not be reported.")
    return metrics


def main() -> None:
    args = config_arg_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    if not cfg.get("external_test"):
        raise SystemExit("This config has no external_test block.")
    run_external_test(cfg)


if __name__ == "__main__":
    main()
