"""One pass over auth.txt.gz -> hourly counts for all 58 days and all accounts.

Every feature the detectors use can be rebuilt from how many times each
(hour, account, source, destination, auth type, logon type, orientation,
result, other-account) combination occurred. Logins repeat heavily within an
hour, so this is far smaller than the raw events, yet it keeps the whole
timeline, so later, label-free days stay available for measuring false alarms.

Nothing is filtered by label (Larroche 2026, arXiv 2607.29390): computer
accounts, local accounts and ANONYMOUS LOGON stay in, and red-team users get
no special treatment. --sample-pct takes a uniform user sample, for laptops
that can't hold everything.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from .io import DAY, HOUR, find_raw, iter_auth, read_redteam

KEYS = [
    "hour", "src_user", "src_comp", "dst_comp", "auth_type",
    "logon_type", "orientation", "result", "other_user",
]


def keep_user(user: str, sample_pct: float, seed: int) -> bool:
    return zlib.crc32(f"{seed}:{user}".encode()) % 10_000 < sample_pct * 100


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    """Raw auth rows -> counts per KEYS combination."""
    return (
        df.with_columns(
            (pl.col("time") // HOUR).alias("hour"),
            (pl.col("dst_user") != pl.col("src_user")).alias("other_user"),
        )
        .group_by(KEYS)
        .agg(pl.len().cast(pl.UInt32).alias("count"))
    )


def compact(
    raw_dir: Path,
    out_dir: Path,
    start_day: int = 0,
    end_day: int | None = None,
    sample_pct: float = 100.0,
    seed: int = 0,
    block_size: int = 128 << 20,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = start_day * DAY
    t1 = end_day * DAY if end_day is not None else None

    cache: dict[str, bool] = {}
    writer = None
    n_read = n_in = n_out = 0
    started = time.time()
    out_path = out_dir / "auth_hourly.parquet"

    for i, df in enumerate(iter_auth(find_raw(raw_dir, "auth"), block_size=block_size)):
        n_read += df.height
        if t1 is not None and df["time"].min() >= t1:  # file is time-ordered
            break
        cond = pl.col("time") >= t0
        if t1 is not None:
            cond &= pl.col("time") < t1
        df = df.filter(cond)
        if sample_pct < 100 and df.height:
            users = df["src_user"].unique().to_list()
            for u in users:
                if u not in cache:
                    cache[u] = keep_user(u, sample_pct, seed)
            df = df.filter(pl.col("src_user").is_in([u for u in users if cache[u]]))
        if df.is_empty():
            continue
        n_in += df.height
        tbl = aggregate(df).to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        n_out += tbl.num_rows
        if i % 10 == 0:
            secs = time.time() - started
            print(
                f"  day {int(df['time'].max()) // DAY:>2} · read {n_read:>13,} · "
                f"wrote {n_out:>12,} rows ({n_in / max(n_out, 1):.1f}x smaller) · "
                f"{n_read / max(secs, 1e-9) / 1e6:.2f}M rows/s · {secs / 60:,.1f} min",
                flush=True,
            )
    if writer is None:
        raise RuntimeError("No rows in the chosen day range.")
    writer.close()

    rt = read_redteam(find_raw(raw_dir, "redteam"))
    rt_cond = pl.col("time") >= t0
    if t1 is not None:
        rt_cond &= pl.col("time") < t1
    rt_in = rt.filter(rt_cond)
    if sample_pct < 100:
        rt_in = rt_in.filter(pl.col("user").is_in([u for u, k in cache.items() if k]))
    rt_in.write_parquet(out_dir / "redteam.parquet")

    meta = {
        "day_range": [start_day, end_day],
        "sample_pct": sample_pct,
        "seed": seed,
        "raw_rows_read": n_read,
        "raw_rows_in_range": n_in,
        "hourly_rows_written": n_out,
        "redteam_events_in_range": rt_in.height,
        "redteam_users_in_range": rt_in["user"].n_unique(),
        "redteam_events_total": rt.height,
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out_dir / "compact_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
