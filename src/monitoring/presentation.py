"""Companion monitoring page: the views Evidently 0.7.23's dashboard cannot draw.

The Evidently UI dashboard supports only counter, bar, line, pie and text panels, with run
timestamps on every chart axis, no tables, no colour control and no annotations. This
module renders the rest as one self-contained HTML page with matplotlib (already a
project dependency): a 2x2 confusion matrix, a metric comparison table, a calibration
chart, feature drift per statistical method, and categorical fairness charts with tables.

Presentation only: every value is read from files `make monitor` has already written
(summary.json, cohort_2025.json, data_drift.json, fairness_groups.csv, calibration.csv).
Nothing is recalculated.

Writes <monitoring.reports_dir>/monitoring_dashboard.html.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position
from matplotlib.ticker import PercentFormatter  # pylint: disable=wrong-import-position

from src.serve.app import FEATURE_GUIDE  # pylint: disable=wrong-import-position


def _describe(code: str) -> str:
    """'Feeling safe at school (FEELSAFE)': the guide's description without its scale note."""
    text = FEATURE_GUIDE.get(code, (code, ""))[0].split(" (")[0]
    return f"{text} ({code})" if text != code else code


NEUTRAL, CURRENT, REFERENCE = "#4A6FA5", "#2F5D8C", "#A7B4C2"
GOOD, BAD, WARN, MUTED = "#2E7D32", "#C0392B", "#D98E04", "#6B7785"
# Audit attributes shown on the page: model features (or derived from one, as ESCS quartiles are).
GROUP_NAMES = {
    "ST004D01T": "Gender",
    "ESCS_QUARTILE": "Socio-economic quartile (ESCS)",
    "IMMIG": "Immigrant background",
}
# Labels per attribute, because the same code means different things (1.0 = Female / Native).
# IMMIG follows the PISA coding: 1 native, 2 second-generation, 3 first-generation.
GROUP_LABELS = {
    "ST004D01T": {"1.0": "Female", "2.0": "Male", "missing": "Not reported"},
    "ESCS_QUARTILE": {"missing": "No ESCS"},
    "IMMIG": {"1.0": "Native", "2.0": "Second generation", "3.0": "First generation",
              "missing": "Not reported"},
}


def _label(attr: str, group) -> str:
    return GROUP_LABELS.get(attr, {}).get(str(group), str(group))
# check id -> (display name, rule shown, value is a proportion)
CHECKS = {
    "recall_2025": ("Recall", ">=", True),
    "drifted_feature_share_vs_2022_test": ("Feature Drift Share", "<", True),
    "prediction_drift_vs_2022_test": ("Prediction Drift", "<", False),
}
# metric key, label, higher is better, shown as percentage
METRICS = [
    ("pr_auc", "PR-AUC", True, False),
    ("macro_f1", "Macro F1", True, False),
    ("balanced_accuracy", "Balanced accuracy", True, True),
    ("roc_auc", "ROC-AUC", True, False),
    ("brier", "Brier score", False, False),
    ("mae", "Score MAE (points)", False, False),
    ("rmse", "Score RMSE (points)", False, False),
]
RC = {"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 12}
CSS = """
body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1F2A37;margin:24px auto;
max-width:1280px;padding:0 16px;background:#fff}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px;padding-bottom:4px;
border-bottom:1px solid #E3E8EE}.meta{color:#6B7785;font-size:12px}a{color:#2F5D8C}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{border:1px solid #E3E8EE;
border-radius:6px;padding:12px}.card h3{font-size:15px;margin:0 0 8px;color:#374151}
.status{display:inline-block;padding:3px 9px;border-radius:10px;font-size:12px;font-weight:600;
margin:0 6px 6px 0}.pass{background:#E8F5E9;color:#2E7D32}.fail{background:#FDECEA;color:#C0392B}
.gap{font-size:15px;font-weight:600;margin:0 0 8px}.gap span{color:#6B7785;font-weight:400;font-size:12px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:5px 8px;text-align:right;
border-bottom:1px solid #EEF1F4}th{color:#6B7785;font-weight:600}td:first-child,th:first-child{text-align:left}
.up{color:#2E7D32}.down{color:#C0392B}.note{color:#6B7785;font-size:13px;margin-top:8px}
.wide{grid-column:1/-1}img{width:100%;height:auto}@media(max-width:760px){.grid{grid-template-columns:1fr}}
@media print{body{margin:0;max-width:none;font-size:11px}a{color:inherit;text-decoration:none}
@page{size:A4;margin:12mm}h1{font-size:17px}h2{font-size:13px;margin:14px 0 6px;break-after:avoid;
page-break-after:avoid}.card{padding:8px;break-inside:avoid;page-break-inside:avoid}
table,.gap{break-inside:avoid;page-break-inside:avoid}.grid{gap:8px}.note{font-size:10px;margin-top:4px}
img{width:100%;height:auto;display:block}
table{font-size:11px}td,th{padding:2px 5px}td:not(:first-child){white-space:nowrap}td.na{white-space:normal}
.gap{font-size:13px}h3{margin-bottom:4px}
h2{margin:10px 0 5px}section>.note{margin-top:3px;font-size:10px}
section+section{break-before:page;page-break-before:always}}
"""


def _pct(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:.1f}%"


def _dec(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.3f}"


def _cohort(source) -> str:
    return f"PISA {source[4:]}" if str(source).startswith("pisa") else str(source)


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _confusion_counts(reports_dir: Path) -> dict:
    """TP/FP/FN/TN for the current cohort, as Evidently counted them (SumValue of cm_* columns)."""
    counts = {}
    for m in json.loads((reports_dir / "cohort_2025.json").read_text())["metrics"]:
        if m["metric_name"].startswith("SumValue(column=cm_"):
            counts[m["config"]["column"]] = int(m["value"])
    return counts


def _feature_drift(reports_dir: Path) -> pd.DataFrame:
    """Per-feature drift score, method and threshold from the Evidently data drift report."""
    rows = [
        {
            "feature": m["config"]["column"],
            "method": m["config"]["method"],
            "threshold": m["config"]["threshold"],
            "score": float(m["value"]),
        }
        for m in json.loads((reports_dir / "data_drift.json").read_text())["metrics"]
        if m["config"].get("type", "").endswith("ValueDrift")
    ]
    return pd.DataFrame(rows)


def confusion_matrix_figure(cm: dict) -> str:
    """2x2 matrix: rows = actual status, columns = model flag."""
    cells = [
        [("TP", cm["cm_tp"], "Correctly identified", GOOD), ("FN", cm["cm_fn"], "Missed", BAD)],
        [
            ("FP", cm["cm_fp"], "Flagged, not at risk", WARN),
            ("TN", cm["cm_tn"], "Not flagged, not at risk", NEUTRAL),
        ],
    ]
    row_totals = [cm["cm_tp"] + cm["cm_fn"], cm["cm_fp"] + cm["cm_tn"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for r, row in enumerate(cells):
        for c, (code, count, label, colour) in enumerate(row):
            ax.add_patch(
                plt.Rectangle(
                    (c, 1 - r), 1, 1, facecolor=colour, alpha=0.16, edgecolor="white", linewidth=3
                )
            )
            share = count / row_totals[r] if row_totals[r] else float("nan")
            centre = 1.5 - r
            ax.text(
                c + 0.5,
                centre + 0.18,
                f"{code}: {count:,}",
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color=colour,
            )
            ax.text(c + 0.5, centre - 0.08, label, ha="center", va="center", fontsize=12)
            ax.text(
                c + 0.5,
                centre - 0.28,
                f"{_pct(share)} of row",
                ha="center",
                va="center",
                fontsize=11,
                color=MUTED,
            )
    ax.set(xlim=(0, 2), ylim=(0, 2), xticks=[0.5, 1.5], yticks=[1.5, 0.5])
    ax.set_xticklabels(["Flagged", "Not flagged"])
    ax.set_yticklabels([f"At risk\n({row_totals[0]:,})", f"Not at risk\n({row_totals[1]:,})"])
    ax.set_xlabel("Model flag")
    ax.set_ylabel("Actual status")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    return _img(fig)


def status_badges(summary: dict) -> str:
    """Human-readable checks: name, observed value, rule with configured threshold, PASS/FAIL."""
    badges = []
    for check in summary["checks"]:
        if check["check"] not in CHECKS or check["passed"] is None:
            continue
        name, rule, as_pct = CHECKS[check["check"]]
        fmt = _pct if as_pct else _dec
        shown = f"{name} {fmt(check['value'])} (target {rule} {fmt(check['threshold'])})"
        css = "pass" if check["passed"] else "fail"
        badges.append(f'<span class="status {css}">{html.escape(shown)} · {check["status"]}</span>')
    return "".join(badges)


def metrics_table(summary: dict) -> str:
    """Reference vs current for the supplementary metrics, coloured by direction of change."""
    ref, cur = summary["quality"]["2022 test"], summary["quality"]["2025"]
    ci = summary["intervals_95"]["2025"]
    rows = []
    for key, label, higher_better, as_pct in METRICS:
        fmt = _pct if as_pct else _dec
        change = cur[key] - ref[key]
        better = change > 0 if higher_better else change < 0
        sign = "+" if change >= 0 else "-"
        shown = f"{sign}{abs(100 * change):.1f} pp" if as_pct else f"{sign}{abs(change):.3f}"
        interval = f"{fmt(ci[key][0])} - {fmt(ci[key][1])}" if key in ci else "n/a"
        rows.append(
            f"<tr><td>{label}</td><td>{fmt(ref[key])}</td><td>{fmt(cur[key])}</td>"
            f'<td class="{"up" if better else "down"}">{shown}</td><td>{interval}</td></tr>'
        )
    names = _cohort(summary["data_source_train"]), _cohort(summary["data_source_current"])
    return (
        f"<table><tr><th>Metric</th><th>{names[0]} (reference)</th><th>{names[1]} (current)</th>"
        "<th>Change</th><th>95% interval (current)</th></tr>" + "".join(rows) + "</table>"
        '<p class="note">Change = current minus reference: a numerical difference, not a test of '
        "statistical significance. Green marks a change in the better direction (lower is better "
        "for the Brier score). Intervals resample individual students only, so they do not capture "
        "the full survey-design uncertainty (school clustering, survey weights and plausible "
        "values). PR-AUC "
        "depends on how common at-risk students are, so compare it across cohorts with care when "
        "the at-risk rate differs.</p>"
    )


def calibration_figure(calibration: pd.DataFrame, names: tuple[str, str]) -> str:
    """Mean risk score against the observed at-risk share per risk-score bin, values labelled."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    for cohort, colour, name in (("2022 test", REFERENCE, names[0]), ("2025", CURRENT, names[1])):
        part = calibration[calibration["cohort"] == cohort]
        ax.plot(part["mean_predicted"], part["observed_rate"], "o-", color=colour, ms=4, label=name)
    current = calibration[calibration["cohort"] == "2025"]
    last_x = -1.0
    for x, y in zip(current["mean_predicted"], current["observed_rate"]):
        if x - last_x >= 0.06:  # skip labels that would overlap the previous one
            ax.annotate(
                f"{100 * y:.0f}%",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=10,
                color=CURRENT,
            )
            last_x = x
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Mean risk score in bin", ylabel="Share actually at risk"
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def drift_figure(drift: pd.DataFrame) -> str:
    """One statistical method: features ranked by score, amber at or above that method's threshold."""
    drift = drift.sort_values("score")
    threshold = float(drift["threshold"].iloc[0])
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(drift) + 1.2))
    colours = [WARN if s >= t else NEUTRAL for s, t in zip(drift["score"], drift["threshold"])]
    ax.barh([_describe(f) for f in drift["feature"]], drift["score"], color=colours, height=0.65)
    ax.axvline(threshold, color=BAD, lw=1, ls="--")
    ax.text(
        threshold, len(drift) - 0.3, f" threshold {threshold}", color=BAD, fontsize=11, va="bottom"
    )
    for y, score in enumerate(drift["score"]):
        ax.text(score, y, f" {score:.3f}", va="center", fontsize=11)
    ax.set_xlim(0, max(drift["score"].max(), threshold) * 1.25)
    ax.set_xlabel(f"{drift['method'].iloc[0]} (0 = identical)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=12)
    return _img(fig)


def fairness_figure(
    rows: pd.DataFrame, overall: float, target: float, title: str, attr: str
) -> str:
    """Recall per eligible group on a 0-100% scale. Lines: overall recall, and the overall recall
    target for context only (it is not a subgroup threshold)."""
    rows = rows.iloc[::-1]
    labels = [_label(attr, g) for g in rows["group"]]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(rows) + 1.1))
    ax.barh(labels, rows["recall"], color=NEUTRAL, height=0.6)
    ax.axvline(overall, color=MUTED, lw=1.2, ls="--")
    ax.axvline(target, color=MUTED, lw=1, ls=":")
    top = len(rows) - 0.45  # labels sit above the bars, on either side of their lines
    ax.text(overall, top, f"overall {_pct(overall)} ", color=MUTED, fontsize=11, ha="right")
    ax.text(target, top, f" target {_pct(target)} (context)", color=MUTED, fontsize=11)
    for y, (recall, gap) in enumerate(zip(rows["recall"], rows["recall_gap"])):
        ax.text(
            min(recall, 0.78) + 0.01,
            y,
            f"{_pct(recall)}  ({100 * gap:+.1f} pp)",
            va="center",
            fontsize=11,
            color="#1F2A37",
        )
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(f"Recall: share of at-risk students flagged, by {title[0].lower() + title[1:]}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return _img(fig)


def between_group_gap(eligible: pd.DataFrame, attr: str) -> str:
    """Largest minus smallest recall among eligible groups, naming both groups."""
    if len(eligible) < 2:
        return '<p class="gap">Between-group recall gap: n/a <span>(fewer than two eligible groups)</span></p>'
    high, low = eligible.loc[eligible["recall"].idxmax()], eligible.loc[eligible["recall"].idxmin()]
    name = lambda r: _label(attr, r["group"])  # noqa: E731
    return (
        f'<p class="gap">Between-group recall gap: {100 * (high["recall"] - low["recall"]):.1f} pp '
        f'<span>({name(high)} {_pct(high["recall"])} vs {name(low)} {_pct(low["recall"])})</span></p>'
    )


def fairness_table(rows: pd.DataFrame, min_n: int, attr: str) -> str:
    """Student count, at-risk count, recall, precision and difference from overall recall."""
    body = []
    for r in rows.itertuples():
        name = html.escape(_label(attr, r.group))
        name += "" if r.sufficient else " (too few)"
        precision = (
            _pct(r.precision) if r.precision_supported else f"N/A — fewer than {min_n} flagged"
        )
        body.append(
            f"<tr><td>{name}</td><td>{r.n:,}</td><td>{r.n_at_risk:,}</td><td>{_pct(r.recall)}</td>"
            f'<td class="{"" if r.precision_supported else "na"}">{precision}</td>'
            f"<td>{100 * r.recall_gap:+.1f} pp</td></tr>"
        )
    return (
        "<table><tr><th>Group</th><th>Students</th><th>At risk</th><th>Recall</th>"
        "<th>Precision</th><th>Difference from Overall Recall</th></tr>"
        + "".join(body)
        + "</table>"
    )


def build_page(reports_dir: str | Path, cfg: dict) -> Path:
    """Render monitoring_dashboard.html from the outputs of `make monitor`."""
    with plt.rc_context(RC):  # readable chart text without changing global matplotlib state
        return _render_page(reports_dir, cfg)


def _render_page(reports_dir: str | Path, cfg: dict) -> Path:
    reports_dir = Path(reports_dir)
    summary = json.loads((reports_dir / "summary.json").read_text())
    fairness = pd.read_csv(reports_dir / "fairness_groups.csv")
    calibration = pd.read_csv(reports_dir / "calibration.csv")
    drift = _feature_drift(reports_dir)
    cur, meta, min_n = summary["quality"]["2025"], summary["metadata"], cfg["min_group_size"]
    names = (_cohort(summary["data_source_train"]), _cohort(summary["data_source_current"]))
    ui_url = cfg["monitoring"].get("ui_url", "")
    back = f' · <a href="{html.escape(ui_url)}">Evidently dashboard</a>' if ui_url else ""
    warning = (
        f'<p class="status fail">{html.escape(summary["WARNING"])}</p>'
        if summary["WARNING"]
        else ""
    )

    excluded = summary["structural_features"]
    structural = (
        f"{len(excluded)} structural features (absent in {names[1]} or more than "
        f"{_pct(cfg['max_missing'])} missing) are excluded from drift: "
        + ", ".join(html.escape(_describe(f)) for f in excluded)
        + "."
        if excluded
        else "0 structural features (absent or mostly missing) are excluded."
    )
    drift_cards = "".join(
        f'<div class="card wide drift"><h3>{html.escape(method)} ({len(part)} features)</h3>{drift_figure(part)}</div>'
        for method, part in drift.groupby("method", sort=False)
    )
    fairness_cards = []
    current = fairness[fairness["cohort"] == "2025"]
    for attr, title in GROUP_NAMES.items():
        rows = current[current["attribute"] == attr]
        if rows.empty:
            continue
        eligible = rows[rows["sufficient"]]
        target = cfg["tuning"]["recall_target"]
        chart = (
            fairness_figure(eligible, cur["recall"], target, title, attr) if not eligible.empty else ""
        )
        fairness_cards.append(
            f'<div class="card wide fair"><h3>{title}</h3>{between_group_gap(eligible, attr)}'
            f"{chart}{fairness_table(rows, min_n, attr)}</div>"
        )

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>At-risk monitoring</title>
<style>{CSS}</style></head><body>
<h1>At-risk identification monitoring</h1>
<p class="meta">Reference: {html.escape(meta["reference"])} · Current: {html.escape(meta["current"])} ·
model {html.escape(meta["model"])} (version {html.escape(meta["model_version"])}) · run {html.escape(meta["run_at"])}
· at risk = maths score below {cfg["target"]["at_risk_threshold"]}{back}</p>
{warning}<p>{status_badges(summary)}</p>

<section><h2>Classification quality</h2>
<div class="grid">
<div class="card"><h3>Confusion matrix ({names[1]}, current)</h3>{confusion_matrix_figure(_confusion_counts(reports_dir))}
<p class="note">Recall {_pct(cur["recall"])} = correctly identified / at risk · Precision {_pct(cur["precision"])}
= correctly identified / flagged</p></div>
<div class="card"><h3>Score reliability (calibration)</h3>{calibration_figure(calibration, names)}
<p class="note">Labels: share actually at risk in each {names[1]} risk-score bin. Risk scores rank students;
they are not calibrated probabilities, so a score of 80% does not mean an 80% chance of being at risk.</p></div>
<div class="card wide"><h3>Supplementary metrics</h3>{metrics_table(summary)}</div>
</div></section>

<section><h2>Feature drift by statistical method</h2>
<p class="note">{summary["monitored_features"]} features monitored for drift. {structural}</p>
<div class="grid">{drift_cards}</div>
<p class="note">Each chart ranks the features measured with one method against that method's threshold;
scores from different methods are not comparable, so they are not ranked together. Amber: at or above
the threshold (drift detected).</p></section>

<section><h2>Fairness by group ({names[1]}, current)</h2>
<p class="note">Between-group recall gap = highest minus lowest recall among eligible groups. Difference from
Overall Recall = group recall minus overall recall, in percentage points. A group is charted only with at
least {min_n} students and {min_n} at-risk students; precision needs {min_n} flagged students.</p>
<div class="grid">{"".join(fairness_cards)}</div></section>
</body></html>"""
    out = reports_dir / "monitoring_dashboard.html"
    out.write_text(page, encoding="utf-8")
    return out
