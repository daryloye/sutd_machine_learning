"""Stage 4 - feature selection and the preprocessing pipeline.

Everything here is fitted on the training set only and lives inside a
scikit-learn Pipeline, so the same transformations are replayed exactly at
validation, test and serving time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def select_features(train: pd.DataFrame, cfg: dict) -> dict[str, list[str]]:
    """Choose the usable features from the config list.

    A feature is kept if it exists in the data, is not entirely constant, and
    is missing for at most `max_missing` of the TRAINING rows.
    """
    limit = cfg["max_missing"]

    def usable(col: str) -> bool:
        return (
            col in train.columns
            and train[col].isna().mean() <= limit
            and train[col].nunique(dropna=True) > 1
        )

    return {
        "numeric": [c for c in cfg["features"]["numeric"] if usable(c)],
        "categorical": [c for c in cfg["features"]["categorical"] if usable(c)],
    }


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding for the given columns.

    Numeric: median imputation with missing-indicator flags, then scaling.
    Categorical: most-frequent imputation, then one-hot encoding with rare
    levels (under 1% of rows) pooled and unseen levels ignored.
    """
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                 sparse_output=False)),
    ])
    transformers = []
    if numeric:
        transformers.append(("num", numeric_steps, numeric))
    if categorical:
        transformers.append(("cat", categorical_steps, categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def feature_frame(df: pd.DataFrame, features: dict[str, list[str]]) -> pd.DataFrame:
    """Model input: the selected columns in a fixed order, missing ones added as NaN.

    Categorical codes are cast to strings so that the encoder sees the same
    type in training and in the API (where JSON may send 1 or "1").
    """
    cols = features["numeric"] + features["categorical"]
    X = df.reindex(columns=cols).copy()
    for c in features["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in features["categorical"]:
        as_num = pd.to_numeric(X[c], errors="coerce")
        # 1.0 and "1" both become "1"; non-numeric labels are kept as they are.
        text = X[c].astype(object).where(as_num.isna(), as_num.map(lambda v: f"{v:g}"))
        X[c] = text.where(X[c].notna(), np.nan).astype(object)
    return X
