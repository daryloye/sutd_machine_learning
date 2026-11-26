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
