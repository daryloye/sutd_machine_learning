# Suggestions

Issues found in an independent review of the whole flow (data processing to monitoring). Neither is fixed in the code yet; each needs a decision because it changes training or evaluation, not only monitoring.

## 1. One plausible value is used as each student's true result

**Issue.** PISA does not give each student one test score. It gives ten *plausible values* (PV1MATH to PV10MATH): random draws from the range of scores the student could have, given their answers and background. The at-risk label is built from PV1MATH alone (`src/data/prepare.py`, `AT_RISK = PV1MATH < 420.07`). A student whose PV1 is just below 420 can have other plausible values above it, so the label is partly chance. Three consequences:

- Recall, precision and the fairness results are computed against one random draw. With another draw they would differ, and that variation is not reported.
- The existing robustness check (`pv_robustness.csv`) re-fits only the score regressor on PV2 and PV3. The at-risk classifier is never checked this way.
- PISA builds plausible values partly from the background questionnaire, the same answers the model uses as inputs. Predicting them from those answers is easier than predicting a student's real attainment, so the results can look better than they would on an independent outcome.

The OECD's guidance is to analyse plausible values together (run the analysis once per value and combine), and not to treat any single value as an individual's score: https://www.oecd.org/en/about/programmes/pisa/how-to-prepare-and-analyse-the-pisa-database.html

**Suggested fix.**
1. Evaluate the classifier once per plausible value: build the at-risk label from PV1 to PV10 in turn, score the same frozen model, and report the mean recall, precision and fairness figures with their spread across the ten values. Apply the same to the 2025 test and to monitoring.
2. State in the README that results describe how well the model recovers PISA's estimated proficiency for the sampled population, not confirmed individual attainment.
3. Before using flags for real decisions about individual students, validate them against an outcome measured independently of the PISA questionnaire, for example school assessment results.

## 2. `TEACHSUP` may measure a different subject in 2022 and 2025

**Issue.** The 2025-ready model (`configs/common_2025.yaml`) keeps every question that exists in both cycles, chosen by whether the column is present and filled in. It does not check that a question *means* the same thing in both. `TEACHSUP` (teacher support) appears to refer to the focus subject of each cycle: support in **mathematics** lessons in 2022, and in **science** lessons in 2025, when science was the focus. If so, the frozen maths model receives a science-teacher measure for 2025. That would break the README's claim that this track "isolates time", and part of the 2025 drop could come from the change of question rather than from the cohort.

OECD descriptions: 2022 https://www.oecd.org/en/publications/2025/06/teacher-support-for-student-learning_1433548a/full-report/component-6.html and 2025 https://www.oecd.org/en/publications/pisa-2025-results-volume-i_73451bc5-en/full-report/student-school-life-and-beyond_861e5904.html

This is not yet confirmed: it needs the variable labels in the raw 2022 and 2025 SPSS files (`STU_QQQ`), which were not available in the review.

**Suggested fix.**
1. Check the variable labels and the questionnaire items behind `TEACHSUP` in both raw files.
2. If the subject differs, remove `TEACHSUP` from `configs/common_2025.yaml`, retrain the 2025-ready track, and re-run the 2025 test and monitoring.
3. Audit the other retained indices the same way, including whether each is scaled the same way across cycles (`BELONG`, `FEELSAFE`, `BULLIED`, `FAMSUP`, `STAFFSHORT`, `EDUSHORT` and the rest of the `common_2025.yaml` list). Record the result next to that list.
