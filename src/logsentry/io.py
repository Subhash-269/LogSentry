"""Readers for the raw LANL files (headerless CSV, optionally gzipped).

pyarrow decompresses .gz paths on the fly, so auth.txt.gz is streamed in
blocks and never fully loaded or unpacked to disk.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv

AUTH_COLS = [
    "time", "src_user", "dst_user", "src_comp", "dst_comp",
    "auth_type", "logon_type", "orientation", "result",
]
RT_COLS = ["time", "user", "src_comp", "dst_comp"]

HOUR = 3600
DAY = 86400


def find_raw(raw_dir: Path, stem: str) -> Path:
    """Return raw_dir/stem.txt.gz or raw_dir/stem.txt, whichever exists."""
    for name in (f"{stem}.txt.gz", f"{stem}.txt"):
        p = raw_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No {stem}.txt(.gz) in {raw_dir}")


def _opts(cols: list[str], block_size: int | None = None):
    ro = pacsv.ReadOptions(column_names=cols, **({"block_size": block_size} if block_size else {}))
    co = pacsv.ConvertOptions(
        column_types={c: (pa.int64() if c == "time" else pa.string()) for c in cols}
    )
    return ro, co


def read_redteam(path: Path) -> pl.DataFrame:
    ro, co = _opts(RT_COLS)
    try:
        tbl = pacsv.read_csv(str(path), read_options=ro, convert_options=co)
    except pa.ArrowInvalid as e:
        raise ValueError(
            f"Could not parse {path}. Expected headerless rows of "
            f"{','.join(RT_COLS)}. Run `logsentry inspect` to see the first lines."
        ) from e
    return pl.from_arrow(tbl)


def iter_auth(path: Path, block_size: int = 64 << 20) -> Iterator[pl.DataFrame]:
    """Yield auth.txt in time-ordered chunks of roughly block_size bytes."""
    ro, co = _opts(AUTH_COLS, block_size)
    reader = pacsv.open_csv(str(path), read_options=ro, convert_options=co)
    for batch in reader:
        yield pl.from_arrow(batch)


def head(path: Path, n: int = 3) -> list[str]:
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [next(f).rstrip("\n") for _ in range(n)]
