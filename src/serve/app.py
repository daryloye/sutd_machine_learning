"""Stage 7 - serving the model as a REST API.

Run:
    uvicorn src.serve.app:app --reload
Then open http://127.0.0.1:8000/docs for the interactive page.

The service is a decision-support demo: it ranks students for extra support.
It must not be used to grade, stream or label individual students.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.serve.predictor import Predictor

log = logging.getLogger("serve")
state: dict = {}
MODELS_DIR = os.environ.get("MODELS_DIR", "models")

# ---------------------------------------------------------------- feature guide
# name: (what it measures, typical values). Ranges are the 10th to 90th
# percentile of Singapore students; OECD indices have mean 0 and SD 1 across OECD.
FEATURE_GUIDE: dict[str, tuple[str, str]] = {
    "ESCS": ("Family economic, social and cultural status (OECD index)", "-0.7 to 1.3"),
    "HISEI": ("Highest parental job status", "32 to 81"),
    "PAREDINT": ("Highest parental education, in years", "12 to 16"),
    "HOMEPOS": ("Home possessions (OECD index)", "-0.8 to 1.3"),
    "ICTRES": ("ICT resources at home (OECD index)", "-0.7 to 1.5"),
    "AGE": ("Age in years", "15.4 to 16.2"),
    "GRADE": ("Grade relative to the usual grade for age 15", "0"),
    "MATHEFF": ("Maths self-efficacy (OECD index)", "-1.1 to 2.1"),
    "ANXMAT": ("Maths anxiety (OECD index)", "-1.3 to 1.4"),
    "PERSEVAGR": ("Perseverance (OECD index)", "-1.0 to 1.1"),
    "CURIOAGR": ("Curiosity (OECD index)", "-0.9 to 1.5"),
    "GROSAGR": ("Growth mindset (OECD index)", "-0.7 to 1.7"),
    "STUDYHMW": ("Study and homework before or after school (frequency, 0 to 10)", "2 to 10"),
    "EXERPRAC": ("Exercise or sport (frequency, 0 to 10)", "0 to 9"),
    "WORKPAY": ("Paid work (frequency, 0 to 10)", "0"),
    "WORKHOME": ("Household work (frequency, 0 to 10)", "0 to 10"),
    "SKIPPING": ("Skipped classes or school days (0 = never)", "0 to 1"),
    "TARDYSD": ("Arrived late for school (0 = never)", "0 to 1"),
    "BELONG": ("Sense of belonging at school (OECD index)", "-1.0 to 0.9"),
    "BULLIED": ("Exposure to bullying (OECD index; higher = more)", "-0.9 to 1.3"),
    "FEELSAFE": ("Feeling safe at school (OECD index)", "-0.8 to 1.1"),
    "TEACHSUP": ("Teacher support in maths lessons (OECD index)", "-0.6 to 1.4"),
    "DISCLIM": ("Disciplinary climate in maths lessons (OECD index)", "-0.8 to 1.6"),
    "RELATST": ("Student-teacher relationships (OECD index)", "-0.9 to 1.5"),
    "FAMSUP": ("Family support (OECD index)", "-1.5 to 0.6"),
    "SCHSIZE": ("School enrolment (students)", "855 to 1,564"),
    "STRATIO": ("Student-teacher ratio", "9.8 to 13.8"),
    "CLSIZE": ("Class size", "28 to 38"),
    "EDUSHORT": ("Shortage of educational material (school, OECD index)", "-1.4 to -0.3"),
    "STAFFSHORT": ("Shortage of staff (school, OECD index)", "-1.5 to 0.8"),
    "SCH_MEAN_ESCS": ("Average ESCS of the student's school", "0.0 to 0.9"),
    "ST004D01T": ("Gender (1 = female, 2 = male)", "1 or 2"),
    "IMMIG": ("Immigrant background (1 = native, 2 = second gen., 3 = first gen.)", "1 to 3"),
    "HISCED": ("Highest parental education level (ISCED)", "3 to 8"),
    "REPEAT": ("Has repeated a grade (0 = no, 1 = yes)", "0 or 1"),
    "MISSSC": ("Missed school for 3+ months (0 = no, 1 = yes)", "0 or 1"),
    "SCHLTYPE": ("School type (1 = private independent, 3 = public)", "1 or 3"),
}

# Two students built from Singapore 2025 data: roughly the 10th and 90th percentile
# on each question. They use only questions asked in both 2022 and 2025.
EXAMPLES = {
    "likely_to_need_support": {
        "summary": "Student likely to need support",
        "description": "Disadvantaged home, low sense of belonging, skips school, little support. "
                       "Uses questions asked in 2022 and 2025, so it works with every model.",
        "value": {"features": {"ESCS": -0.74, "HISEI": 32.5, "PAREDINT": 12, "HOMEPOS": -0.85,
                               "SKIPPING": 1, "TARDYSD": 1, "BELONG": -1.0, "BULLIED": 1.26,
                               "TEACHSUP": -0.59, "FAMSUP": -1.52, "SCH_MEAN_ESCS": -0.04}},
    },
    "unlikely_to_need_support": {
        "summary": "Student unlikely to need support",
        "description": "Advantaged home, attends regularly, feels supported.",
        "value": {"features": {"ESCS": 1.28, "HISEI": 80.75, "PAREDINT": 16, "HOMEPOS": 1.33,
                               "SKIPPING": 0, "TARDYSD": 0, "BELONG": 0.94, "BULLIED": -0.87,
                               "TEACHSUP": 1.44, "FAMSUP": 0.57, "SCH_MEAN_ESCS": 0.92}},
    },
    "maths_attitudes_2022_model": {
        "summary": "Maths attitudes (2022 maths model only)",
        "description": "MATHEFF and ANXMAT were not asked in 2025. The 2025-ready and science "
                       "models list them under unknown_features and ignore them.",
        "value": {"features": {"ESCS": -1.2, "MATHEFF": -0.5, "ANXMAT": 0.8,
                               "ST004D01T": 1, "IMMIG": 1}},
    },
}


def model_label(manifest: dict) -> str:
    """Which of the three model tracks is loaded, in plain words."""
    if manifest.get("target") == "PV1SCIE":
        return "Science, trained on PISA 2025"
    if "MATHEFF" in manifest["features"]["numeric"]:
        return "Maths, trained on PISA 2022 (all 37 questions)"
    return "Maths, 2025-ready: trained on PISA 2022, questions asked in both 2022 and 2025"


def _read_manifest() -> dict | None:
    try:
        return json.loads((Path(MODELS_DIR) / "manifest.json").read_text())
    except (OSError, ValueError):
        return None


def _question_table(manifest: dict | None) -> str:
    """Markdown table of the loaded model's questions, shown under POST /predict."""
    if not manifest:
        return "See **GET /features** for the questions this model uses."
    names = manifest["features"]["numeric"] + manifest["features"]["categorical"]
    rows = "\n".join(f"| `{n}` | {FEATURE_GUIDE.get(n, ('', ''))[0]} | {FEATURE_GUIDE.get(n, ('', ''))[1]} |"
                      for n in names)
    return ("Questions this model uses. Typical values are the 10th to 90th percentile in "
            "Singapore; OECD indices have mean 0 and SD 1 across the OECD.\n\n"
            "| Name | What it measures | Typical values |\n|---|---|---|\n" + rows)


_MANIFEST = _read_manifest()


def _loaded_label() -> str:
    try:
        return model_label(_MANIFEST) if _MANIFEST else "see GET /health"
    except KeyError:
        return "see GET /health"


DESCRIPTION = f"""
Ranks secondary-school students in Singapore by their risk of falling below
PISA proficiency Level 2, so a support team can decide who to offer tuition
places to first. Built on OECD PISA survey answers.

**Model loaded:** {_loaded_label()}

### How to use this page
1. Open **POST /predict** below.
2. Pick a student from the **Examples** list, or edit the numbers.
   The table under POST /predict explains each question and its typical values.
3. Click **Execute** and scroll down to **Response body**.

Any question you leave out is filled with a typical value, so you can send
only the ones you know and change one at a time to see the risk move.

### Reading the result
| Field | Meaning |
|---|---|
| `predicted_score` | Predicted PISA score (Level 2 starts at about 420 for maths) |
| `at_risk_probability` | Risk score from 0 to 1; use it to rank students, not as a literal chance |
| `flag_for_support` | `true` when the risk score is at or above `threshold` |
| `unknown_features` | Questions this model does not use; they were ignored |

*Decision support only: a teacher reviews every flag. Not for grading or streaming students.*
"""

TAGS = [
    {"name": "Score a student", "description": "Send one student's survey answers, get a risk score back."},
    {"name": "About the model", "description": "The questions the loaded model uses."},
    {"name": "Service", "description": "Health checks for monitoring: which model is loaded, and a liveness ping."},
]


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["predictor"] = Predictor(MODELS_DIR)
    yield
    state.clear()


app = FastAPI(
    title="Student support prioritisation · PISA Singapore",
    version="1.1.0",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    lifespan=lifespan,
    swagger_ui_parameters={"defaultModelsExpandDepth": -1,  # hide the Schemas list
                           "tryItOutEnabled": True,
                           "displayRequestDuration": True},
)


class StudentFeatures(BaseModel):
    """Survey answers for one student. Any question may be left out; it is then imputed."""
    features: dict[str, Optional[Union[float, str]]] = Field(
        ..., description="Question name -> value. See GET /features for names and typical values.")
    student_id: Optional[str] = Field(
        None, description="Optional id, only written to the prediction log to join labels later. Never a feature.")


class Prediction(BaseModel):
    model_config = {"json_schema_extra": {"examples": [{
        "predicted_score": 494.4, "at_risk_probability": 0.7873, "flag_for_support": True,
        "threshold": 0.5087, "unknown_features": [], "model_data_source": "pisa2022"}]}}

    predicted_score: float = Field(..., description="Predicted PISA score")
    at_risk_probability: float = Field(..., description="Risk score 0-1, for ranking students")
    flag_for_support: bool = Field(..., description="True when at_risk_probability >= threshold")
    threshold: float = Field(..., description="Cut-off set on validation data to catch 80% of at-risk students")
    unknown_features: list[str] = Field(..., description="Names this model does not use (ignored)")
    model_data_source: str = Field(..., description="PISA cycle the model was trained on")


@app.middleware("http")
async def log_latency(request: Request, call_next):
    """Record per-request latency - the first thing to monitor in production."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = 1000 * (time.perf_counter() - start)
    response.headers["X-Latency-ms"] = f"{ms:.1f}"
    log.info("%s %s %.1f ms", request.method, request.url.path, ms)
    return response


@app.post("/predict", response_model=Prediction, tags=["Score a student"],
          summary="Score one student",
          description="Returns the predicted score, the risk score and whether to flag the "
                      "student for support.\n\n" + _question_table(_MANIFEST))
def predict(student: StudentFeatures = Body(..., openapi_examples=EXAMPLES)) -> Prediction:
    p: Predictor = state["predictor"]
    known = set(p.feature_names)
    unknown = sorted(k for k in student.features if k not in known)
    if not known.intersection(student.features):
        raise HTTPException(status_code=422, detail="No recognised feature supplied. See GET /features.")
    out = p.predict(pd.DataFrame([student.features])).iloc[0]
    result = Prediction(
        predicted_score=round(float(out.predicted_score), 1),
        at_risk_probability=round(float(out.at_risk_probability), 4),
        flag_for_support=bool(out.flag_for_support),
        threshold=p.threshold,
        unknown_features=unknown,
        model_data_source=str(p.manifest.get("data_source")),
    )
    log_path = os.environ.get("PREDICTION_LOG")
    if log_path:  # monitoring hook: one JSON line per prediction (configs/monitoring.yaml prediction_log)
        try:
            _log_prediction(Path(log_path), student, result, p, float(out.at_risk_probability))
        except OSError as exc:  # monitoring must never cost the caller their prediction
            log.warning("Prediction log not written (%s): %s", log_path, exc)
    return result


def _log_prediction(path: Path, student: StudentFeatures, result: Prediction, p: Predictor, proba: float) -> None:
    """Append the request and the response to a JSONL file. The probability is unrounded,
    so it agrees with flag_for_support at the threshold."""
    line = {"ts": datetime.now(timezone.utc).isoformat(), "model": model_label(p.manifest),
            "student_id": student.student_id, "features": student.features,
            "at_risk_probability": proba, "flag_for_support": result.flag_for_support,
            "predicted_score": result.predicted_score, "threshold": result.threshold}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


@app.get("/features", tags=["About the model"], summary="Questions this model uses")
def features() -> dict:
    """Each question the loaded model uses, what it measures and its typical values in Singapore."""
    p: Predictor = state["predictor"]
    guide = {name: {"measures": FEATURE_GUIDE.get(name, ("", ""))[0],
                    "typical_values": FEATURE_GUIDE.get(name, ("", ""))[1]}
             for name in p.feature_names}
    return {"model": model_label(p.manifest), "numeric": p.features["numeric"],
            "categorical": p.features["categorical"], "guide": guide}


@app.get("/health", tags=["Service"], summary="Status and loaded model")
def health() -> dict:
    p: Predictor = state["predictor"]
    return {"status": "ok", "model": model_label(p.manifest),
            "regressor": p.manifest["best_regressor"],
            "classifier": p.manifest["best_classifier"], "data_source": p.manifest.get("data_source")}


@app.get("/ping", tags=["Service"], summary="Liveness check", response_class=PlainTextResponse)
def ping() -> str:
    """Minimal liveness check for uptime monitors: answers 'pong'."""
    return "pong"
