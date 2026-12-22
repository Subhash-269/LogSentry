"""Ranking metrics for sparse labels.

precision@k answers the analyst's question: of the k alerts I read, how many
were the red team? With hundreds of positives in millions of rows, every
precision gets a Wilson 95% interval so small-k noise is visible.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

DEFAULT_KS = (10, 25, 50, 100, 200)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def to_level(scores: pl.DataFrame, level: str) -> pl.DataFrame:
    if level == "hour":
        return scores
    if level == "day":  # an analyst reviews a user-day; take its worst hour
        return scores.group_by("src_user", "day").agg(pl.col("score").max(), pl.col("label").max())
    raise ValueError(level)


def ranking_metrics(scores: pl.DataFrame, level: str, ks=DEFAULT_KS) -> dict:
    df = to_level(scores, level).sort("score", descending=True)
    y = df["label"].to_numpy().astype(int)
    total = int(y.sum())
    out = {
        "level": level,
        "rows": len(y),
        "positives": total,
        "base_rate": total / len(y) if len(y) else math.nan,
        "average_precision": float(average_precision_score(y, df["score"].to_numpy())) if total else math.nan,
        "at_k": [],
    }
    cum = np.cumsum(y)
    for k in ks:
        k = min(k, len(y))
        hits = int(cum[k - 1]) if k else 0
        lo, hi = wilson(hits, k)
        prec = hits / k if k else math.nan
        out["at_k"].append({
            "k": k, "hits": hits, "precision": prec,
            "ci_low": lo, "ci_high": hi, "recall": hits / total if total else math.nan,
            # A random ranking expects base_rate * k hits; lift is how many times better.
            "random_hits": out["base_rate"] * k,
            "lift": prec / out["base_rate"] if total else math.nan,
        })
    return out


def markdown_table(model: str, results: list[dict]) -> str:
    lines = [
        f"### {model}",
        "",
        "| level | k | hits | random would get | precision@k (95% CI) | lift | recall@k |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in results:
        for a in r["at_k"]:
            lines.append(
                f"| user-{r['level']} | {a['k']} | {a['hits']} | {a['random_hits']:.2f} | "
                f"{a['precision']:.2f} ({a['ci_low']:.2f}–{a['ci_high']:.2f}) | "
                f"{a['lift']:,.0f}× | {a['recall']:.3f} |"
            )
    lines.append("")
    for r in results:
        lines.append(
            f"- user-{r['level']}: {r['rows']:,} rows, {r['positives']} positives "
            f"(base rate {r['base_rate']:.2e}), average precision {r['average_precision']:.3f}"
        )
    return "\n".join(lines)
