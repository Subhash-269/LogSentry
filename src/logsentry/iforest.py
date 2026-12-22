"""Isolation Forest baseline. Labels are never shown to the model."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from .features import COUNT_FEATURES, FEATURES


def design_matrix(feats: pl.DataFrame) -> np.ndarray:
    X = feats.select(
        [pl.col(c).log1p() if c in COUNT_FEATURES else pl.col(c) for c in FEATURES]
    ).to_numpy()
    return np.nan_to_num(X.astype(np.float64))


def score_iforest(feats: pl.DataFrame, seed: int = 0, n_estimators: int = 300) -> pl.DataFrame:
    X = design_matrix(feats)
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(4096, len(X)),
        random_state=seed,
        n_jobs=-1,
    ).fit(X)
    # score_samples is higher for normal points; flip so higher = more anomalous.
    return feats.select("src_user", "hour", "day", "label").with_columns(
        pl.Series("score", -model.score_samples(X))
    )
