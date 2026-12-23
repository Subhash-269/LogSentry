"""Isolation Forest, refit every day on the days before it.

Scoring day d uses a model fit only on days [d - train_days, d), so no score
ever depends on the future (Larroche 2026; lanl-auth-assurance shows random
splits inflate AUC from ~0.4 to ~0.97). Labels are never shown to the model.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from .features import COUNT_FEATURES, FEATURES


def design_matrix(feats: pl.DataFrame) -> np.ndarray:
    X = feats.select(
        [pl.col(c).log1p() if c in COUNT_FEATURES else pl.col(c) for c in FEATURES]
    ).to_numpy()
    return np.nan_to_num(X.astype(np.float32))


def score_iforest_rolling(
    feats: pl.DataFrame,
    train_days: int = 14,
    seed: int = 0,
    n_estimators: int = 200,
    min_train_rows: int = 500,
    log=print,
) -> pl.DataFrame:
    days = sorted(feats["day"].unique().to_list())
    parts = []
    for d in days:
        train = feats.filter(pl.col("day").is_between(d - train_days, d - 1))
        if train.height < min_train_rows:
            continue
        test = feats.filter(pl.col("day") == d)
        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(4096, train.height),
            random_state=seed + d,
            n_jobs=-1,
        ).fit(design_matrix(train))
        parts.append(
            test.select("src_user", "day", "hour", "label").with_columns(
                pl.Series("score", -model.score_samples(design_matrix(test)))
            )
        )
        log(f"  iforest day {d:>2}: trained on {train.height:,} rows, scored {test.height:,}")
    if not parts:
        raise RuntimeError("No day had enough earlier data to train on.")
    return pl.concat(parts)
