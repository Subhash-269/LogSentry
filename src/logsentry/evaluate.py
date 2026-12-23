"""Ranking metrics for very sparse labels.

- precision@k with a Wilson 95% interval, the random-ranking expectation and lift.
- Recall at a daily alert budget: an analyst reads the top b accounts each day;
  what share of red-team account-days do they see? (AuthBench-style.)
- Ties are broken at random with a fixed seed. Rule baselines produce many
  tied integer scores, and sorting ties by row order would leak whatever
  order the rows happened to be in.

ROC-AUC is deliberately not reported: on LANL even weak detectors reach ~0.95.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

DEFAULT_KS = (10, 50, 100, 500)
DEFAULT_BUDGETS = (10, 50, 500)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _tiebreak(df: pl.DataFrame, seed: int) -> pl.DataFrame:
    return df.with_columns(pl.Series("_tb", np.random.default_rng(seed).random(df.height)))


def ranking_metrics(scores: pl.DataFrame, ks=DEFAULT_KS, seed: int = 0) -> dict:
    df = _tiebreak(scores, seed).sort(["score", "_tb"], descending=[True, False])
    y = df["label"].to_numpy().astype(int)
    total, n = int(y.sum()), len(y)
    base = total / n if n else math.nan
    out = {
        "rows": n,
        "positives": total,
        "base_rate": base,
        "average_precision": float(average_precision_score(y, df["score"].to_numpy())) if total else math.nan,
        "at_k": [],
    }
    cum = np.cumsum(y)
    for k in ks:
        k = min(k, n)
        hits = int(cum[k - 1]) if k else 0
        lo, hi = wilson(hits, k)
        prec = hits / k if k else math.nan
        out["at_k"].append({
            "k": k, "hits": hits, "precision": prec, "ci_low": lo, "ci_high": hi,
            "recall": hits / total if total else math.nan,
            "random_hits": base * k,
            "lift": prec / base if total else math.nan,
        })
    return out


def budget_metrics(day_scores: pl.DataFrame, budgets=DEFAULT_BUDGETS, seed: int = 0) -> list[dict]:
    """Each day, the analyst reads the top-b account-days."""
    ranked = (
        _tiebreak(day_scores, seed)
        .sort(["day", "score", "_tb"], descending=[False, True, False])
        .with_columns(pl.int_range(pl.len()).over("day").alias("_rank"))
    )
    total = int(ranked["label"].sum())
    days = ranked["day"].n_unique()
    out = []
    for b in budgets:
        top = ranked.filter(pl.col("_rank") < b)
        hits = int(top["label"].sum())
        out.append({
            "budget_per_day": b, "days": days, "alerts": top.height, "hits": hits,
            "recall": hits / total if total else math.nan,
            "precision": hits / top.height if top.height else math.nan,
        })
    return out


def evaluate_methods(methods: dict[str, dict[str, pl.DataFrame]], seed: int = 0) -> dict:
    return {
        name: {
            "day": ranking_metrics(lv["day"], seed=seed),
            "hour": ranking_metrics(lv["hour"], seed=seed),
            "budget": budget_metrics(lv["day"], seed=seed),
        }
        for name, lv in methods.items()
    }


def _p(a: dict) -> str:
    return f"{a['precision']:.3f} ({a['ci_low']:.3f}–{a['ci_high']:.3f})"


def markdown_report(results: dict) -> str:
    any_m = next(iter(results.values()))
    ks = [a["k"] for a in any_m["day"]["at_k"]]
    bs = [b["budget_per_day"] for b in any_m["budget"]]
    d = any_m["day"]
    lines = [
        "### User-day (primary)",
        "",
        f"{d['rows']:,} account-days over {any_m['budget'][0]['days']} scored days, "
        f"{d['positives']} red-team account-days, base rate {d['base_rate']:.2e}.",
        "",
        "| method | " + " | ".join(f"p@{k} (95% CI)" for k in ks) + f" | lift@{ks[1]} | AP | "
        + " | ".join(f"recall @{b}/day" for b in bs) + " |",
        "|---|" + "---|" * len(ks) + "---:|---:|" + "---:|" * len(bs),
    ]
    for name, r in results.items():
        a = r["day"]["at_k"]
        lines.append(
            f"| {name} | " + " | ".join(_p(x) for x in a) + f" | {a[1]['lift']:,.1f}× | "
            f"{r['day']['average_precision']:.4f} | "
            + " | ".join(f"{b['recall']:.3f}" for b in r["budget"]) + " |"
        )
    h = any_m["hour"]
    lines += [
        "",
        "### User-hour",
        "",
        f"{h['rows']:,} account-hours, {h['positives']} red-team account-hours, base rate {h['base_rate']:.2e}.",
        "",
        f"| method | p@{ks[1]} (95% CI) | lift@{ks[1]} | AP |",
        "|---|---|---:|---:|",
    ]
    for name, r in results.items():
        a = r["hour"]["at_k"][1]
        lines.append(f"| {name} | {_p(a)} | {a['lift']:,.1f}× | {r['hour']['average_precision']:.4f} |")
    return "\n".join(lines)
