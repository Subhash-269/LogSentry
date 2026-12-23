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


def cmd_compact(a):
    from .compact import compact

    meta = compact(Path(a.raw), Path(a.interim), start_day=a.start_day, end_day=a.end_day,
                   sample_pct=a.sample_pct, seed=a.seed)
    print(json.dumps(meta, indent=2))


def cmd_features(a):
    from .features import attach_labels, build_day_features, build_features

    interim, out = Path(a.interim), Path(a.processed)
    out.mkdir(parents=True, exist_ok=True)
    hourly = pl.scan_parquet(interim / "auth_hourly.parquet")
    rt = pl.read_parquet(interim / "redteam.parquet")
    hour = attach_labels(build_features(hourly, warmup_days=a.warmup_days), rt, "hour")
    hour.write_parquet(out / "features_hour.parquet")
    day = attach_labels(build_day_features(hourly, warmup_days=a.warmup_days), rt, "day")
    day.write_parquet(out / "features_day.parquet")
    print(
        f"{hour.height:,} account-hours · {day.height:,} account-days · "
        f"{hour['src_user'].n_unique():,} accounts · days {hour['day'].min()}–{hour['day'].max()}\n"
        f"red team: {int(hour['label'].sum())} account-hours, {int(day['label'].sum())} account-days"
    )


def cmd_score(a):
    from .baselines import baseline_scores, day_from_hours
    from .evaluate import evaluate_methods, markdown_report
    from .iforest import score_iforest_rolling

    proc, res = Path(a.processed), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    hour = pl.read_parquet(proc / "features_hour.parquet")
    day = pl.read_parquet(proc / "features_day.parquet")

    if_hour = score_iforest_rolling(hour, train_days=a.train_days, seed=a.seed)
    # Compare every method on the same days: the ones the rolling model could score.
    scored = if_hour["day"].unique().to_list()
    hour, day = hour.filter(pl.col("day").is_in(scored)), day.filter(pl.col("day").is_in(scored))

    methods = baseline_scores(hour, day, seed=a.seed)
    methods["iforest"] = {"hour": if_hour, "day": day_from_hours(if_hour, day)}
    for name, lv in methods.items():
        lv["day"].write_parquet(res / f"{name}_day_scores.parquet")

    results = evaluate_methods(methods, seed=a.seed)
    (res / "metrics.json").write_text(json.dumps(results, indent=2))
    md = markdown_report(results)
    (res / "metrics.md").write_text(md, encoding="utf-8")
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

    s = sub.add_parser("compact", help="one pass over auth.txt.gz -> hourly counts (Parquet)")
    s.add_argument("--start-day", type=int, default=0)
    s.add_argument("--end-day", type=int, default=None, help="exclusive; default: to the end (day 58)")
    s.add_argument("--sample-pct", type=float, default=100.0,
                   help="uniform share of accounts to keep (red-team accounts get no special treatment)")
    s.set_defaults(fn=cmd_compact)

    s = sub.add_parser("features", help="user-hour features + labels")
    s.add_argument("--warmup-days", type=int, default=1)
    s.set_defaults(fn=cmd_features)

    s = sub.add_parser("score", help="baselines + rolling Isolation Forest, evaluated side by side")
    s.add_argument("--train-days", type=int, default=14, help="days of history each daily model sees")
    s.set_defaults(fn=cmd_score)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
