"""User-hour and user-day features, built from the hourly counts.

"Account" means src_user: people (U123@DOM1), computer accounts (C45$@DOM1)
and ANONYMOUS LOGON alike. Every history feature looks only backwards:
"new destination" means never reached by this account earlier in the data.
"""

from __future__ import annotations

import polars as pl

from .io import HOUR  # noqa: F401  (re-exported for callers)

COUNT_FEATURES = ["n_events", "n_dst", "n_src", "n_new_dst", "n_logon_types"]
FRAC_FEATURES = [
    "frac_new_dst", "fail_frac", "ntlm_frac", "kerberos_frac",
    "network_frac", "interactive_frac", "other_user_frac",
]
RATIO_FEATURES = ["n_events_vs_past", "n_dst_vs_past"]
FEATURES = COUNT_FEATURES + FRAC_FEATURES + RATIO_FEATURES + ["hour_of_day"]


def _share(cond: pl.Expr) -> pl.Expr:
    """Share of events (weighted by count) where cond holds."""
    return pl.when(cond).then(pl.col("count")).otherwise(0).sum() / pl.col("count").sum()


def _vs_past(col: str) -> pl.Expr:
    """col / (1 + mean of this account's earlier active hours). First hour -> col/(1+col)."""
    prior_n = pl.int_range(pl.len()).over("src_user")
    prior_mean = (pl.col(col).cum_sum().over("src_user") - pl.col(col)) / prior_n
    prior_mean = prior_mean.fill_nan(None).fill_null(pl.col(col))
    return (pl.col(col) / (1 + prior_mean)).alias(f"{col}_vs_past")


def _with_first_contact(hourly: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    lf = hourly.lazy().with_columns(pl.col("count").cast(pl.Int64), (pl.col("hour") // 24).alias("day"))
    first = lf.group_by("src_user", "dst_comp").agg(pl.col("hour").min().alias("first_hour"))
    return lf.join(first, on=["src_user", "dst_comp"])


def _drop_warmup(df: pl.DataFrame, warmup_days: int) -> pl.DataFrame:
    # The first days have no history: every destination looks new.
    return df.filter(pl.col("day") >= int(df["day"].min()) + warmup_days)


def build_features(hourly: pl.DataFrame | pl.LazyFrame, warmup_days: int = 1) -> pl.DataFrame:
    feats = (
        _with_first_contact(hourly)
        .group_by("src_user", "hour", "day")
        .agg(
            pl.col("count").sum().alias("n_events"),
            pl.col("dst_comp").n_unique().alias("n_dst"),
            pl.col("src_comp").n_unique().alias("n_src"),
            pl.col("dst_comp").filter(pl.col("first_hour") == pl.col("hour")).n_unique().alias("n_new_dst"),
            pl.col("logon_type").n_unique().alias("n_logon_types"),
            _share(pl.col("result") == "Fail").alias("fail_frac"),
            _share(pl.col("auth_type") == "NTLM").alias("ntlm_frac"),
            _share(pl.col("auth_type") == "Kerberos").alias("kerberos_frac"),
            _share(pl.col("logon_type") == "Network").alias("network_frac"),
            _share(pl.col("logon_type").is_in(["Interactive", "RemoteInteractive"])).alias("interactive_frac"),
            _share(pl.col("other_user")).alias("other_user_frac"),
        )
        .sort("src_user", "hour")
        .with_columns(
            (pl.col("n_new_dst") / pl.col("n_dst")).alias("frac_new_dst"),
            (pl.col("hour") % 24).alias("hour_of_day"),
            _vs_past("n_events"),
            _vs_past("n_dst"),
        )
        .with_columns(pl.col(FRAC_FEATURES + RATIO_FEATURES).cast(pl.Float32))
        .collect(engine="streaming")
    )
    return _drop_warmup(feats, warmup_days)


def build_day_features(hourly: pl.DataFrame | pl.LazyFrame, warmup_days: int = 1) -> pl.DataFrame:
    """One row per (account, day): what the rule baselines rank on."""
    day = (
        _with_first_contact(hourly)
        .group_by("src_user", "day")
        .agg(
            pl.col("count").sum().alias("n_events_day"),
            pl.col("dst_comp").n_unique().alias("n_dst_day"),
            pl.col("dst_comp").filter(pl.col("first_hour") // 24 == pl.col("day")).n_unique().alias("n_new_dst_day"),
        )
        .collect(engine="streaming")
    )
    return _drop_warmup(day, warmup_days)


def attach_labels(feats: pl.DataFrame, redteam: pl.DataFrame, level: str = "hour") -> pl.DataFrame:
    """label = 1 if the red team used this account during this hour (or day)."""
    unit = 3600 if level == "hour" else 86400
    pos = (
        redteam.select(pl.col("user").alias("src_user"), (pl.col("time") // unit).alias(level))
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    )
    return feats.join(pos, on=["src_user", level], how="left").with_columns(pl.col("label").fill_null(0))
