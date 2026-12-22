"""Synthetic auth + red-team files in the exact LANL format.

For tests and for running the pipeline before the real download finishes.
Normal users log in to their home machine and a few usual servers during work
hours; a handful of compromised accounts fan out over NTLM to many new
machines at night. The attack is deliberately easy: this checks the plumbing,
it is not a benchmark.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import polars as pl

from .io import AUTH_COLS, RT_COLS


def _write_gz(df: pl.DataFrame, path: Path) -> None:
    buf = io.BytesIO()
    df.write_csv(buf, include_header=False)
    with gzip.open(path, "wb") as f:
        f.write(buf.getvalue())


def make_synthetic(
    out_dir: Path,
    n_users: int = 300,
    n_comps: int = 500,
    days: int = 10,
    n_attackers: int = 3,
    attack_day: int = 6,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    comps = [f"C{i}" for i in range(1, n_comps + 1)]
    servers, desktops = comps[:40], comps[40:]
    rows: list[tuple] = []

    users = [f"U{u}@DOM1" for u in range(1, n_users + 1)]
    homes = {u: desktops[i % len(desktops)] for i, u in enumerate(users)}
    for u in users:
        usual = list(rng.choice(servers, size=int(rng.integers(2, 6)), replace=False))
        for d in range(days):
            for h in range(24):
                for _ in range(rng.poisson(4.0 if 8 <= h < 18 else 0.15)):
                    t = (d * 24 + h) * 3600 + int(rng.integers(0, 3600))
                    dst = homes[u] if rng.random() < 0.3 else usual[int(rng.integers(len(usual)))]
                    r = rng.random()
                    auth = "Kerberos" if r < 0.85 else ("NTLM" if r < 0.93 else "Negotiate")
                    lt = "Interactive" if dst == homes[u] else "Network"
                    res = "Fail" if rng.random() < 0.02 else "Success"
                    rows.append((t, u, u, homes[u], dst, auth, lt, "LogOn", res))

    # Machine-account noise, which the subset step must drop.
    for hr in range(days * 24):
        for _ in range(5):
            c = comps[int(rng.integers(n_comps))]
            rows.append((hr * 3600 + int(rng.integers(3600)), f"{c}$@DOM1", f"{c}$@DOM1",
                         c, servers[0], "Negotiate", "Service", "LogOn", "Success"))

    rt_rows: list[tuple] = []
    attackers = [users[int(i)] for i in rng.choice(n_users, size=n_attackers, replace=False)]
    for u in attackers:
        targets = rng.choice(desktops, size=15, replace=False)
        for j, dst in enumerate(targets):
            t = (attack_day * 24 + 2 + j // 6) * 3600 + int(rng.integers(3600))
            res = "Fail" if j % 5 == 4 else "Success"
            rows.append((t, u, u, homes[u], str(dst), "NTLM", "Network", "LogOn", res))
            if res == "Success":
                rt_rows.append((t, u, homes[u], str(dst)))

    auth = pl.DataFrame(rows, schema=AUTH_COLS, orient="row").sort("time")
    rt = pl.DataFrame(rt_rows, schema=RT_COLS, orient="row").sort("time")
    _write_gz(auth, out_dir / "auth.txt.gz")
    _write_gz(rt, out_dir / "redteam.txt.gz")
    return {"auth_rows": auth.height, "redteam_rows": rt.height, "attackers": attackers}
