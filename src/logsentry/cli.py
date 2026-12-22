"""Command line: logsentry <step>. Run `logsentry -h` for the list."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

from .io import DAY, find_raw, head, read_redteam


def cmd_synth(a):
    from .synth import make_synthetic

    info = make_synthetic(Path(a.raw), n_users=a.users, days=a.days, seed=a.seed)
    print(json.dumps(info, indent=2))


def cmd_inspect(a):
    raw = Path(a.raw)
    for stem in ("auth", "redteam"):
        p = find_raw(raw, stem)
        print(f"{p.name}  ({p.stat().st_size / 1e9:.2f} GB)")
        for line in head(p):
            print("   ", line)
    rt = read_redteam(find_raw(raw, "redteam"))
    days = rt.with_columns((pl.col("time") // DAY).alias("day"))
    print(
        f"\nred team: {rt.height} events · {rt['user'].n_unique()} users · "
        f"{rt['src_comp'].n_unique()} source / {rt['dst_comp'].n_unique()} destination computers · "
        f"days {days['day'].min()}–{days['day'].max()}"
    )
    per_day = days.group_by("day").len().sort("day")
    for d, n in per_day.iter_rows():
        print(f"  day {d:>2}  {n:>4}  {'█' * max(1, n // 5)}")


def cmd_subset(a):
    from .subset import subset

    meta = subset(Path(a.raw), Path(a.interim), days=a.days, lead_days=a.lead_days,
                  sample_pct=a.sample_pct, seed=a.seed, start_day=a.start_day)
    print(json.dumps(meta, indent=2))


def cmd_features(a):
    from .features import attach_labels, build_features

    interim, out = Path(a.interim), Path(a.processed)
    out.mkdir(parents=True, exist_ok=True)
    feats = build_features(pl.scan_parquet(interim / "auth.parquet"), warmup_days=a.warmup_days)
    feats = attach_labels(feats, pl.read_parquet(interim / "redteam.parquet"))
    feats.write_parquet(out / "features.parquet")
    print(
        f"{feats.height:,} user-hours · {feats['src_user'].n_unique():,} users · "
        f"{int(feats['label'].sum())} red-team user-hours · days "
        f"{feats['day'].min()}–{feats['day'].max()}"
    )


def cmd_iforest(a):
    from .evaluate import markdown_table, ranking_metrics
    from .iforest import score_iforest

    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    feats = pl.read_parquet(Path(a.processed) / "features.parquet")
    scores = score_iforest(feats, seed=a.seed)
    scores.write_parquet(res / "iforest_scores.parquet")
    metrics = [ranking_metrics(scores, lvl) for lvl in ("hour", "day")]
    (res / "iforest_metrics.json").write_text(json.dumps(metrics, indent=2))
    md = markdown_table("Isolation Forest", metrics)
    (res / "iforest_metrics.md").write_text(md, encoding="utf-8")
    print(md)


def main(argv=None):
    # Windows consoles default to cp1252, which can't print the bars and symbols.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="logsentry")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--interim", default="data/interim")
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results")
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write fake LANL-format files to --raw")
    s.add_argument("--users", type=int, default=300)
    s.add_argument("--days", type=int, default=10)
    s.set_defaults(fn=cmd_synth)

    sub.add_parser("inspect", help="peek at raw files and red-team timing").set_defaults(fn=cmd_inspect)

    s = sub.add_parser("subset", help="stream auth.txt into a Parquet slice")
    s.add_argument("--days", type=int, default=14)
    s.add_argument("--lead-days", type=int, default=3)
    s.add_argument("--start-day", type=int, default=None)
    s.add_argument("--sample-pct", type=float, default=100.0,
                   help="uniform share of users to keep (red-team users get no special treatment)")
    s.set_defaults(fn=cmd_subset)

    s = sub.add_parser("features", help="user-hour features + labels")
    s.add_argument("--warmup-days", type=int, default=2)
    s.set_defaults(fn=cmd_features)

    sub.add_parser("iforest", help="Isolation Forest scores + precision@k").set_defaults(fn=cmd_iforest)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
