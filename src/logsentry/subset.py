"""Cut auth.txt (~1B rows) down to a laptop-sized slice.

Keeps a time window around the red-team activity and either every human
(U-prefixed) user or a uniform hash sample of them. Red-team users are NOT
force-included: that would raise the share of positives in the slice above
the real base rate and inflate precision@k. Machine accounts (C123$) and
ANONYMOUS LOGON are dropped: the detectors model people.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from .io import DAY, find_raw, iter_auth, read_redteam


def choose_window(rt: pl.DataFrame, days: int, lead_days: int, start_day: int | None):
    """Window of `days` days starting `lead_days` before the first red-team event."""
    if start_day is None:
        start_day = max(0, int(rt["time"].min()) // DAY - lead_days)
    return start_day * DAY, (start_day + days) * DAY


def keep_user(user: str, sample_pct: float, seed: int) -> bool:
    return zlib.crc32(f"{seed}:{user}".encode()) % 10_000 < sample_pct * 100


def subset(
    raw_dir: Path,
    out_dir: Path,
    days: int = 14,
    lead_days: int = 3,
    sample_pct: float = 100.0,
    seed: int = 0,
    start_day: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rt = read_redteam(find_raw(raw_dir, "redteam"))
    t0, t1 = choose_window(rt, days, lead_days, start_day)

    cache: dict[str, bool] = {}
    writer = None
    n_read = n_kept = 0
    started = time.time()
    out_path = out_dir / "auth.parquet"

    for i, df in enumerate(iter_auth(find_raw(raw_dir, "auth"))):
        n_read += df.height
        if df["time"].min() >= t1:  # file is time-ordered: nothing more to keep
            break
        df = df.filter(
            pl.col("time").is_between(t0, t1, closed="left")
            & pl.col("src_user").str.starts_with("U")
        )
        if df.is_empty():
            continue
        users = df["src_user"].unique().to_list()
        for u in users:
            if u not in cache:
                cache[u] = sample_pct >= 100 or keep_user(u, sample_pct, seed)
        df = df.filter(pl.col("src_user").is_in([u for u in users if cache[u]]))
        if df.is_empty():
            continue
        tbl = df.to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        n_kept += df.height
        if i % 20 == 0:
            print(
                f"  read {n_read:>13,} rows · kept {n_kept:>11,} · "
                f"day {int(df['time'].max()) // DAY} · {time.time() - started:,.0f}s",
                flush=True,
            )
    if writer is None:
        raise RuntimeError("No rows fell in the window. Check --start-day / the red-team range.")
    writer.close()

    kept = {u for u, k in cache.items() if k}
    rt_in = rt.filter(
        pl.col("time").is_between(t0, t1, closed="left") & pl.col("user").is_in(list(kept))
    )
    rt_in.write_parquet(out_dir / "redteam.parquet")

    meta = {
        "window_days": [t0 // DAY, t1 // DAY],
        "sample_pct": sample_pct,
        "seed": seed,
        "rows_read": n_read,
        "rows_kept": n_kept,
        "users_kept": len(kept),
        "redteam_users_kept": rt_in["user"].n_unique(),
        "users_seen": len(cache),
        "redteam_events_in_window": rt_in.height,
        "redteam_events_total": rt.height,
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "subset_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
