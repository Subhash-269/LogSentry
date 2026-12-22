"""User-hour features and labels.

One row per (src_user, hour) in which that user authenticated. Every
"history" feature looks only backwards in time, so the same code can score
a live stream later without leaking the future.
"""

from __future__ import annotations

import polars as pl

from .io import DAY, HOUR

# Counts get log1p before modelling; the rest are already fractions or ratios.
COUNT_FEATURES = ["n_events", "n_dst", "n_src", "n_new_dst", "n_logon_types"]
FRAC_FEATURES = [
    "frac_new_dst", "fail_frac", "ntlm_frac", "kerberos_frac",
    "network_frac", "interactive_frac", "other_user_frac",
]
RATIO_FEATURES = ["n_events_vs_past", "n_dst_vs_past"]
FEATURES = COUNT_FEATURES + FRAC_FEATURES + RATIO_FEATURES + ["hour_of_day"]


def _vs_past(col: str) -> pl.Expr:
    """col / (1 + mean of this user's earlier active hours). First hour -> col/(1+col)."""
    prior_n = pl.int_range(pl.len()).over("src_user")
    prior_mean = (pl.col(col).cum_sum().over("src_user") - pl.col(col)) / prior_n
    prior_mean = prior_mean.fill_nan(None).fill_null(pl.col(col))
    return (pl.col(col) / (1 + prior_mean)).alias(f"{col}_vs_past")


def build_features(auth: pl.DataFrame | pl.LazyFrame, warmup_days: int = 2) -> pl.DataFrame:
    lf = auth.lazy().with_columns((pl.col("time") // HOUR).alias("hour"))

    # When did this user first reach this destination (within the slice)?
    first = lf.group_by("src_user", "dst_comp").agg(pl.col("hour").min().alias("first_hour"))
    lf = lf.join(first, on=["src_user", "dst_comp"])

    feats = (
        lf.group_by("src_user", "hour")
        .agg(
            pl.len().alias("n_events"),
            pl.col("dst_comp").n_unique().alias("n_dst"),
            pl.col("src_comp").n_unique().alias("n_src"),
            pl.col("dst_comp").filter(pl.col("first_hour") == pl.col("hour")).n_unique().alias("n_new_dst"),
            pl.col("logon_type").n_unique().alias("n_logon_types"),
            (pl.col("result") == "Fail").mean().alias("fail_frac"),
            (pl.col("auth_type") == "NTLM").mean().alias("ntlm_frac"),
            (pl.col("auth_type") == "Kerberos").mean().alias("kerberos_frac"),
            (pl.col("logon_type") == "Network").mean().alias("network_frac"),
            pl.col("logon_type").is_in(["Interactive", "RemoteInteractive"]).mean().alias("interactive_frac"),
            (pl.col("dst_user") != pl.col("src_user")).mean().alias("other_user_frac"),
        )
        .sort("src_user", "hour")
        .with_columns(
            (pl.col("n_new_dst") / pl.col("n_dst")).alias("frac_new_dst"),
            (pl.col("hour") % 24).alias("hour_of_day"),
            (pl.col("hour") // 24).alias("day"),
            _vs_past("n_events"),
            _vs_past("n_dst"),
        )
        .collect(engine="streaming")
    )

    # The first days have no history: every destination looks "new". Use them
    # as history only.
    first_day = int(feats["day"].min())
    return feats.filter(pl.col("day") >= first_day + warmup_days)


def attach_labels(feats: pl.DataFrame, redteam: pl.DataFrame) -> pl.DataFrame:
    """label = 1 if the red team used this user's account during this hour."""
    pos = (
        redteam.select(pl.col("user").alias("src_user"), (pl.col("time") // HOUR).alias("hour"))
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    )
    return feats.join(pos, on=["src_user", "hour"], how="left").with_columns(
        pl.col("label").fill_null(0)
    )


__all__ = ["FEATURES", "COUNT_FEATURES", "build_features", "attach_labels", "DAY"]
