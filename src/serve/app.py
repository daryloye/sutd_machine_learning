"""Stage 7 - lightweight serving demo.

Run:
    uvicorn src.serve.app:app --reload
Then open http://127.0.0.1:8000/docs for the interactive page.

The service is a decision-support demo: it ranks students for extra support.
It must not be used to grade, stream or label individual students.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional, Union

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.serve.predictor import Predictor

log = logging.getLogger("serve")
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["predictor"] = Predictor(os.environ.get("MODELS_DIR", "models"))
    yield
    state.clear()


app = FastAPI(title="Student support prioritisation (PISA, Singapore)", version="1.0.0", lifespan=lifespan)


class StudentFeatures(BaseModel):
    """Questionnaire answers for one student. Any feature may be omitted; it is then imputed."""
    features: dict[str, Optional[Union[float, str]]] = Field(
        ..., examples=[{"ESCS": -1.2, "MATHEFF": -0.5, "ANXMAT": 0.8, "ST004D01T": 1, "IMMIG": 1}])


class Prediction(BaseModel):
    predicted_score: float
    at_risk_probability: float
    flag_for_support: bool
    threshold: float
    unknown_features: list[str]
    model_data_source: str


@app.middleware("http")
async def log_latency(request: Request, call_next):
    """Record per-request latency - the first thing to monitor in production."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = 1000 * (time.perf_counter() - start)
    response.headers["X-Latency-ms"] = f"{ms:.1f}"
    log.info("%s %s %.1f ms", request.method, request.url.path, ms)
    return response


@app.get("/health")
def health() -> dict:
    p: Predictor = state["predictor"]
    return {"status": "ok", "regressor": p.manifest["best_regressor"],
            "classifier": p.manifest["best_classifier"], "data_source": p.manifest.get("data_source")}


@app.get("/features")
def features() -> dict:
    """The feature names the model expects."""
    return state["predictor"].features


@app.post("/predict", response_model=Prediction)
def predict(student: StudentFeatures) -> Prediction:
    p: Predictor = state["predictor"]
    known = set(p.feature_names)
    unknown = sorted(k for k in student.features if k not in known)
    if not known.intersection(student.features):
        raise HTTPException(status_code=422, detail="No recognised feature supplied. See GET /features.")
    out = p.predict(pd.DataFrame([student.features])).iloc[0]
    return Prediction(
        predicted_score=round(float(out.predicted_score), 1),
        at_risk_probability=round(float(out.at_risk_probability), 4),
        flag_for_support=bool(out.flag_for_support),
        threshold=p.threshold,
        unknown_features=unknown,
        model_data_source=str(p.manifest.get("data_source")),
    )
