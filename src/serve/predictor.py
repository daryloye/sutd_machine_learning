"""Loads the trained artifacts once and scores students. Shared by the API and the batch script."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.features.build import feature_frame
from src.utils import read_json


class Predictor:
    """Best regressor + best classifier + decision threshold, behind one method."""

    def __init__(self, models_dir: str | Path = "models") -> None:
        models_dir = Path(models_dir)
        self.manifest = read_json(models_dir / "manifest.json")
        self.features = self.manifest["features"]
        self.regressor = joblib.load(models_dir / f"reg_{self.manifest['best_regressor']}.joblib")
        clf_name = self.manifest["best_classifier"]
        self.classifier = joblib.load(models_dir / f"clf_{clf_name}.joblib")
        self.threshold = float(self.manifest["thresholds"][clf_name])

    @property
    def feature_names(self) -> list[str]:
        return self.features["numeric"] + self.features["categorical"]

    def predict(self, records: pd.DataFrame) -> pd.DataFrame:
        """Score a table of students. Unknown columns are ignored, absent ones are imputed."""
        X = feature_frame(records, self.features)
        proba = self.classifier.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "predicted_score": self.regressor.predict(X),
            "at_risk_probability": proba,
            "flag_for_support": proba >= self.threshold,
        }, index=records.index)
