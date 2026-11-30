# Predicting student performance in Singapore (PISA 2022 and 2025)

SUTD 61.501 Production Ready Machine Learning, Group 8. Theme: AI for Social Good.

I train on the Singapore sample of OECD PISA 2022 (6,606 fifteen-year-olds in 164 schools), where maths was the focus subject, and test on the Singapore sample of PISA 2025, released in September 2026. I use classical machine learning only to answer these questions:

- **Task A, regression:** how well can a student's maths score be predicted from family background, home resources, attitudes and school context?
- **Task B, classification:** can students at risk of falling below the PISA baseline (Level 2, about 420 points) be flagged early enough to prioritise support, and is the model fair across gender, socio-economic and immigrant groups?
- **Out-of-time test:** do the 2022 models, frozen, still work on the 2025 cohort?
- **Science track:** the same two tasks for science on PISA 2025, where science was the focus subject.

The intended use is ranking students for extra support. It is not for grading, streaming or labelling anyone.

No deep learning is used anywhere in this repository.

## Pipeline

```
raw OECD .sav files
   -> extract   (src/data/extract.py)     Singapore rows + school columns -> parquet
   -> validate  (src/data/validate.py)    schema, ranges, missingness report
   -> prepare   (src/data/prepare.py)     derived columns, split grouped by school
   -> train     (src/models/train.py)     8 regressors, 6 classifiers, random search
   -> evaluate  (src/models/evaluate.py)  test metrics, bias audit, all figures
   -> external  (src/models/external_test.py)  frozen 2022 models on PISA 2025: metrics, drift, bias
   -> serve     (src/serve/)              FastAPI endpoint and batch ranking script
```

## Setup

Python 3.13 on a laptop CPU is enough. No GPU is needed.

```bash
git clone <this repo> && cd student-performance-sg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The raw data is free from the OECD and needs no registration.

1. Download [STU_QQQ_SPSS.zip](https://webfs.oecd.org/pisa2022/STU_QQQ_SPSS.zip) (student questionnaire, about 2 GB unzipped) and [SCH_QQQ_SPSS.zip](https://webfs.oecd.org/pisa2022/SCH_QQQ_SPSS.zip) (school questionnaire). Both are listed on the [PISA 2022 Database page](https://www.oecd.org/en/data/datasets/pisa-2022-database.html).
2. Unzip into `data/raw/` so that these two files exist:
   - `data/raw/CY08MSP_STU_QQQ.sav`
   - `data/raw/CY08MSP_SCH_QQQ.sav`
3. Run `make data`. This writes `data/interim/pisa2022_sgp.parquet`, a few megabytes.

4. For the 2025 test and the science track, download the PISA 2025 student and school questionnaire files (SPSS) from the OECD "PISA 2025 Database" page into `data/raw/2025/`, set their file names under `external_test` in `configs/config.yaml` and `paths` in `configs/science_2025.yaml` (the names there are placeholders), then run `make data-2025`. This writes `data/interim/pisa2025_sgp.parquet`, which both uses share.

Shortcut: the extracted Singapore files are on Google Drive at `<ADD LINK>`. Place it at `data/interim/pisa2022_sgp.parquet` and skip steps 1 to 3.

`make data` prints any column named in `configs/config.yaml` that it cannot find in the OECD files. Fix names in the config only; the rest of the pipeline adapts.

## Reproduce everything

```bash
make data        # once, needs the raw files
make data-2025   # once, needs the 2025 raw files
make all         # validate -> prepare -> train -> evaluate -> 2025 out-of-time test
make science     # the same pipeline for science on PISA 2025 (configs/science_2025.yaml)
```

or stage by stage: `make validate`, `make prepare`, `make train`, `make evaluate`.

Outputs:

| Path | Content |
| --- | --- |
| `reports/metrics.json` | headline test metrics with bootstrap confidence intervals |
| `reports/model_comparison.csv` | every model on validation and test |
| `reports/bias_audit.csv` | error, recall and false-positive rate per group |
| `reports/failure_cases.csv` | the largest over- and under-predictions |
| `reports/pv_robustness.csv` | best regressor re-fitted on other plausible values |
| `reports/experiments.csv` | log of every training run (parameters, seed, scores) |
| `reports/figures/*.png` | every figure in the report |
| `models/` | fitted pipelines and `manifest.json` |
| `reports/external_2025/` | 2022 test vs 2025 metrics, `psi.csv` (drift), `feature_availability.csv`, 2025 bias audit, figure 09 |
| `reports/science_2025/`, `models/science_2025/` | every output above, for the science track |

All randomness is controlled by `seed` in `configs/config.yaml`.

### Figures

`make figures` regenerates all of them from the saved models.

| File | Shows |
| --- | --- |
| `01_data_overview.png` | score distribution; score against socio-economic status |
| `02_model_comparison.png` | test RMSE and PR-AUC for every model |
| `03_regression_fit.png` | predicted against actual; residuals |
| `04_classification.png` | precision-recall curves, precision and recall at top k, calibration |
| `05_learning_curve.png` | training and cross-validation error against training size |
| `06a/06b_importance_*.png` | permutation importance for each task |
| `07_shap_summary.png` | SHAP summary for the best regressor (tree or linear models) |
| `08_bias_audit.png` | signed error, recall and false-positive rate by group |
| `external_2025/figures/09_external_2025.png` | 2022 test vs 2025 for the best model and the ESCS-only baseline; largest feature shifts |

## Smoke test without the OECD download

```bash
make demo-data   # writes SYNTHETIC stand-ins for 2022 and 2025 with the same column names
make all
make science
make test        # 15 tests, about 45 seconds
```

The synthetic file exists only to prove the code runs. Every output produced from it is stamped `SYNTHETIC` and must not be reported.

## Serving demo

```bash
make serve       # http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"features": {"ESCS": -1.2, "MATHEFF": -0.5, "ANXMAT": 0.8, "ST004D01T": 1}}'
```

The response holds the predicted score, the at-risk probability and whether the student passes the support threshold. Omitted features are imputed. Each response carries an `X-Latency-ms` header.

`make batch` ranks a whole file of students by risk and writes `reports/ranked_students.csv`.

## Docker

One `Dockerfile` builds two images.

| Image | Build and run | Contents |
|---|---|---|
| `serve` (default) | `make docker-build` then `make docker-run` | The API and one model track, from `requirements-serve.txt`. It runs as a non-root user and has a health check on `/health`. |
| `pipeline` | `make docker-test` | Full requirements. It runs the 15 tests by default. Mount `data/`, `models/` and `reports/` to run any pipeline stage inside it. |

- `make bundle` copies only `manifest.json` and the two deployed models into `dist/models/<track>`. That is about 1 MB for maths, instead of the 190 MB in `models/`.
- Choose a model track with `TRACK=common` or `TRACK=science`.
- `make docker-smoke` starts the serve image, calls `/health` and `/predict`, then stops it.
- `docker compose up --build` does the same as `make docker-build docker-run`.

## Deployment on AWS

`deploy/aws/` pushes the serve image to Amazon ECR and runs it on one EC2 instance on port 80. Container logs go to CloudWatch, and models and reports are copied to a private, versioned S3 bucket.

```bash
make aws-push       # build for linux/amd64, push to ECR
make aws-deploy     # EC2 + security group; prints http://<ip>/docs when healthy
make aws-artifacts  # models/, reports/, configs/ to S3
make aws-teardown   # terminate the instance afterwards
```

The scripts work with AWS Academy Learner Lab (it uses `LabInstanceProfile` and us-east-1) and with a personal account. On Windows, run them from Git Bash. Setup, settings and troubleshooting are in [deploy/aws/README.md](deploy/aws/README.md).

## Design decisions

- **Split by school.** Students in a school resemble each other, so train, validation and test never share a school (`GroupShuffleSplit`, `GroupKFold`).
- **Plausible values.** The target is `PV1MATH`. The best model is re-fitted on `PV2MATH` and `PV3MATH` to show the result does not depend on one draw. The ten values are not averaged, because that shrinks the score variance.
- **No leakage.** Reading and science scores, and all other plausible values, are never inputs. A test enforces this.
- **Baselines.** Every model is compared with predicting the mean and with a one-feature model on socio-economic status alone. The second baseline is the real bar: targeting support by family background is what a school could do without any ML.
- **Imbalance.** Only about 8% of students are at risk, so models use class weights, are tuned on PR-AUC, and the decision threshold is set on validation to reach 80% recall.
- **Bias audit.** Results are broken down by gender, immigrant background, socio-economic quartile and home language, and the best classifier is re-trained without the sensitive attributes for comparison.

## Results

From the run on the real PISA 2022 Singapore data (6,606 students, 164 schools; test set 1,058 students from held-out schools). Plausible values PV2 and PV3 give R² 0.475 and 0.480. A random split instead of the school split would have reported R² 0.556: the difference is leakage.

| Task | Model | Test metric | Baseline (ESCS only) |
| --- | --- | --- | --- |
| A. Regression | Gradient boosting (ridge and lasso tie on test) | RMSE = 71.4 (95% CI 68.1–74.6), MAE = 56.0, R² = 0.465 | RMSE = 92.2, R² = 0.109 |
| B. At-risk | Logistic regression (C = 0.005) | PR-AUC = 0.378, precision = 0.280, recall = 0.714; precision in top 10% = 0.368 | PR-AUC = 0.180; precision in top 10% = 0.226 |
| 2025 out-of-time test (maths, full model) | Same models, frozen | RMSE = 101.8, R² = 0.136, recall = 0.949, PR-AUC = 0.354 (13 features not asked in 2025) | PR-AUC = 0.272 |
| 2025 out-of-time test (common features) | See `reports/external_2025_common` | R² 0.29 → 0.27, recall 0.75 → 0.61 (below the 80% target: retrain), PR-AUC 0.26 → 0.38; precision in top 10% 0.42 vs 0.34 for ESCS only | |
| C. Science (2025) | See `reports/science_2025` | Lasso: RMSE = 84.5, R² = 0.381; logistic: PR-AUC = 0.375, precision in top 10% = 0.424 | R² = 0.161; PR-AUC = 0.256 | |

## Limitations

- The models describe associations in two survey years. They do not show that changing a factor would change a score.
- PISA measures 15-year-olds on a low-stakes test; it is not PSLE or O-Level performance.
- Survey weights are used for descriptive statistics only, and a single plausible value is used for training.
- School identifiers are anonymised, so no external school information can be linked.

## Repository layout

```
configs/config.yaml     paths, seed, feature list, tuning budget, 2025 test files
configs/science_2025.yaml  science track: inherits config.yaml, changes cycle and target
src/data/               extract, validate, prepare, make_synthetic
src/features/build.py   feature selection and preprocessing pipeline
src/models/             train, evaluate, external_test (PISA 2025)
src/serve/              FastAPI app, batch scoring, shared predictor, model bundle
notebooks/              01_eda, 02_results
tests/                  pytest suite
reports/                generated metrics, tables and figures
Dockerfile              pipeline and serve images; requirements-serve.txt for the API
deploy/aws/             ECR push, EC2 deploy, S3 artefacts, teardown
```

## Data citation

OECD (2023), PISA 2022 Database, https://www.oecd.org/en/data/datasets/pisa-2022-database.html
OECD (2026), PISA 2025 Database, https://www.oecd.org/en/about/programmes/pisa.html (see "PISA 2025 Database")

## PISA 2025 notes

- Maths was the focus subject in 2022 and science in 2025, so maths is trained on 2022 and science on 2025.
- The out-of-time test never refits anything: features, scaling, weights and the decision threshold all come from the 2022 run. A feature the 2025 questionnaire did not ask is filled with the 2022 training median and listed in `feature_availability.csv`.
- If recall on 2025 falls below the 80% target, the monitoring rule says retrain; the log prints a warning when that happens.
- Verify the 2025 file names and the science Level 2 cut score (409.54 on the 2015-2022 scale) against the PISA 2025 documentation before reporting results.

## Monitoring with Evidently AI

`configs/monitoring.yaml` covers the 2025-ready model (`make common`). It answers two different questions, kept apart on purpose:

| | Retrospective evaluation (`make monitor`) | Prospective intervention (`make intervene`) |
| --- | --- | --- |
| Question | Does the model trained on PISA 2022 still work on the 2025 cohort? | Which 2025 students should be offered support? |
| Uses 2025 test scores | Yes: they give the true at-risk labels that recall is measured against | No: test scores and the at-risk label are removed before scoring |
| Output | `reports/monitoring_common/`: Evidently reports, `summary.json`, dashboard | `reports/intervention_2025/`: every student ranked by risk, with the flag (git-ignored) |

Both use the frozen model and the decision threshold from its manifest. Nothing is refitted. The reference is the 2022 held-out test set (1,058 students from schools never used in training or to set the threshold). The current data is all 6,551 PISA 2025 students, scored in one batch.

### Retrospective evaluation

| Priority | Check | Pass/fail rule and where it comes from |
| --- | --- | --- |
| Primary | Classification quality: recall, false-negative rate, precision, macro F1, balanced accuracy, PR-AUC, ROC-AUC, confusion matrix | recall ≥ 0.80, `tuning.recall_target`. The rest are reported only |
| Primary | Schema and data quality: features absent or more than 40% missing in 2025 are *structural* changes and are left out of drift | `max_missing` |
| Primary | Data drift per feature, against the 2022 test and the 2022 train sets | Evidently defaults for samples over 1,000: normed Wasserstein (numeric), Jensen–Shannon (categorical), 0.1; dataset drift when half the columns drift. PSI (0.1 / 0.2) is reported alongside |
| Secondary | Prediction and target drift: risk score, flag rate, actual at-risk rate; score model error as mean signed error, MAE and RMSE (signed errors can cancel, so MAE and RMSE show the accuracy) | reported only |
| Supplementary | Recall, false-negative rate and precision by gender, immigrant background and ESCS quartile, each group run on its own rows | groups under `min_group_size` (30) are marked as too small |

A failed check is logged as a warning and shown in the report. Once every report is saved, the monitor command names the failed checks and exits with code 1, so `make monitor` exits non-zero and a scheduler or CI job sees the failure. On the real data recall fails, so `make: *** [monitor] Error 1` (make reporting the command's code 1) is the expected ending: it means a check failed, not that the run crashed.

The Evidently dashboard (`make monitor-ui`, http://localhost:8001) opens with the headline tiles (recall, false-negative rate, share of features drifted, rows evaluated) and a reference-vs-current chart, followed by three sections. The self-hosted Evidently 0.7.23 UI does not display dashboard tabs, so each section starts with a header panel:

| Section | Shows |
| --- | --- |
| Classification Quality | recall, precision, exact TP / FP / FN / TN counts; PR-AUC, macro F1 and balanced accuracy with 95% intervals, ROC-AUC, Brier score and the highest-score calibration bin, for the current and reference data |
| Intervention Workload | rows flagged and their split by observed label (TP, FP, FN); flag rate vs positive-class rate, reference vs current |
| Data and Prediction Drift | share of features drifted, prediction drift, ESCS missing share, positive-class rate; structural features and the largest PSI shifts |

Fairness is on the companion page (`make monitor-page`): recall per gender, immigrant background and ESCS quartile, including rows with no answer, with each group's size, positives, recall gap and precision. All three are model inputs, or derived from one (ESCS quartiles). Each group also has its own Evidently report under the Reports tab.

Panel comments are generic: what each metric measures and its configured threshold. Outcomes come only from the run: the metric values, and PASS or FAIL in the titles of checked metrics (recall against `tuning.recall_target`, drifted share against Evidently's dataset-drift share). Model and run details (classifier, version hash, threshold, run id, time, git commit, coverage) are in `summary.json` under `metadata`.

The 2022-vs-2025 charts need one Evidently run per cohort, so `cohort_2022` and `cohort_2025` are dated by PISA assessment year. These are real cohort dates, not a timeline. Every run of `make monitor` carries one run id, and the dashboard shows only the latest run, so repeated runs never mix. Metrics Evidently does not compute (PR-AUC, macro F1, balanced accuracy, intervals, calibration) are shown as text panels built from `summary.json`. Beside the Evidently reports, `reports/monitoring_common/` holds `summary.json` (checks with status, intervals, calibration, run metadata), `calibration.csv` (reliability table per cohort), `feature_availability.csv`, `psi.csv` and `fairness_groups.csv` (with recall gaps). Settings: `calibration_bins` in `configs/monitoring.yaml`; the intervals reuse `evaluation.bootstrap_draws` and `seed`. Every report is under the Reports tab. The "Datasets" tab stays empty on purpose, because runs are stored without the student rows.

The intervals are unweighted bootstraps over students for this frozen model and one plausible value; they leave out school clustering, survey weights and plausible-value uncertainty, so the true uncertainty is wider. In the workload counts, 'at risk' means a PISA 2025 maths score below 420.07 (Level 2); whether flagged students received or benefited from support was not evaluated.

The risk score ranks students; it is not a calibrated probability. The model was trained with class weights, so in `calibration.csv` the predicted risk sits well above the observed at-risk share in the low-risk bins.

Results on the real PISA data: recall 0.750 → 0.6128 (below the 0.80 target), PR-AUC 0.257 → 0.377, at-risk rate 7.9% → 11.7%, and 62.5% of features drifted against the 2022 test. The largest shifts are FEELSAFE (PSI 1.41), STAFFSHORT (0.50), TEACHSUP (0.25) and SCH_MEAN_ESCS (0.25). Recall is much lower for at-risk students from advantaged homes (top ESCS quartiles) than for those from disadvantaged homes. By immigrant background, recall is 63.7% for native students, 42.6% for second-generation and 32.7% for first-generation students. The score model's MAE rises from 62.8 to 72.5 points (RMSE 80.1 → 93.5), and it over-predicts 2025 scores by 28.7 points on average.

Even on the 2022 test the model reached 0.75 rather than 0.80: the threshold was set at exactly 80% recall on the 25 validation schools and did not carry over to 25 different schools. The further drop on 2025 is expected. Maths was the focus subject in 2022 and a minor one in 2025, so the 2025 maths scores rest on fewer questions, the maths-attitude questions were not asked, and the at-risk share rose. Monitoring shows that the model misses its target on the new cohort and by how much; the action is to retrain on 2025.

### Prospective intervention

`make intervene` ranks every 2025 student by risk score and flags those at or above the model's threshold. It works only from survey answers. Every PISA plausible value, the target score and the at-risk label are dropped first, students are never filtered by whether they have a score, and scoring refuses to run if an outcome could reach the model. A test checks that scrambling every test score leaves the flags unchanged. The flags are for a teacher to review, not for grading or streaming students. Read them together with the retrospective results: on this cohort, the model's recall was 0.61.

### Run-through

These git-ignored files must come from the machine that trained the model: `models/common/`, `data/processed/common/train.parquet` and `test.parquet`, and `data/interim/pisa2025_sgp.parquet`. `make monitor` stops and lists anything missing. Do not run `make common` to fill the gap: it retrains, and a retrained model can differ from the original (ridge and random forest tie on validation RMSE).

```bash
pip install -r requirements.txt     # adds evidently==0.7.23 (pipeline only, never the serve image)
make monitor                        # retrospective evaluation -> reports/monitoring_common/ (exits non-zero if a check fails)
make intervene                      # prospective flags -> reports/intervention_2025/ (git-ignored)
make monitor-ui                     # dashboard on http://localhost:8001
make monitor-page                   # companion page on http://localhost:8002/monitoring_dashboard.html
```

With Docker: `make bundle`, then `MODEL_TRACK=common docker compose up --build` starts the API on :8000 and the Evidently UI on :8001; run `make monitor` on the host. Each `make monitor` adds a new run to the workspace; delete `monitoring/` to start clean.

**Live traffic (production hook).** When the API runs with `PREDICTION_LOG` set, it appends every `/predict` request and response (unrounded risk score, flag, threshold, optional `student_id`) to that JSON-lines file. A failed write is logged and never blocks the prediction. Nothing in the repo reads the log yet; it is there so real traffic can later be passed to the same checks.

Monitoring adds four tests to the suite (19 in total): offline reports with numeric checks, the monitoring helpers on known numbers, prediction logging, and that intervention flags do not depend on outcomes.
