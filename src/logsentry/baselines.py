"""Baselines every model must beat.

- random: what precision@k means with no skill (the base rate).
- distinct_dst: rank accounts by how many computers they reached. In the
  AuthBench audit this label-free count beat every published detector.
- first_time_dst: rank by destinations the account had never reached before,
  the "first authentication" rule from Bowman et al. (RAID 2020).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _rand(n: int, seed: int) -> pl.Series:
    return pl.Series("score", np.random.default_rng(seed).random(n))


def baseline_scores(hour: pl.DataFrame, day: pl.DataFrame, seed: int = 0) -> dict[str, dict[str, pl.DataFrame]]:
    hk = hour.select("src_user", "day", "hour", "label")
    dk = day.select("src_user", "day", "label")
    return {
        "random": {
            "hour": hk.with_columns(_rand(hk.height, seed)),
            "day": dk.with_columns(_rand(dk.height, seed + 1)),
        },
        "distinct_dst": {
            "hour": hk.with_columns(hour["n_dst"].cast(pl.Float64).alias("score")),
            "day": dk.with_columns(day["n_dst_day"].cast(pl.Float64).alias("score")),
        },
        "first_time_dst": {
            "hour": hk.with_columns(hour["n_new_dst"].cast(pl.Float64).alias("score")),
            "day": dk.with_columns(day["n_new_dst_day"].cast(pl.Float64).alias("score")),
        },
    }


def day_from_hours(hour_scores: pl.DataFrame, day: pl.DataFrame) -> pl.DataFrame:
    """A model's user-day score is its worst hour that day."""
    worst = hour_scores.group_by("src_user", "day").agg(pl.col("score").max())
    return day.select("src_user", "day", "label").join(worst, on=["src_user", "day"], how="inner")
