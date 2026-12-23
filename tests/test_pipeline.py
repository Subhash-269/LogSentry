import json

import polars as pl
import pytest

from logsentry.cli import main
from logsentry.compact import aggregate, keep_user
from logsentry.evaluate import budget_metrics, ranking_metrics, wilson
from logsentry.features import attach_labels, build_day_features, build_features

H = 3600


def raw(rows):
    cols = ["time", "src_user", "dst_user", "src_comp", "dst_comp",
            "auth_type", "logon_type", "orientation", "result"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def test_aggregate_counts_repeats():
    r = ("U1@D", "U1@D", "C1", "C2", "Kerberos", "Network", "LogOn", "Success")
    agg = aggregate(raw([(0, *r), (10, *r), (H + 1, *r)]))
    assert sorted(agg["count"].to_list()) == [1, 2]
    assert agg["count"].sum() == 3


def test_features_by_hand():
    def row(t, dst, auth="Kerberos", res="Success", du="U1@D"):
        return (t, "U1@D", du, "C1", dst, auth, "Network", "LogOn", res)

    hourly = aggregate(raw([
        row(0, "C2"), row(10, "C2", res="Fail"), row(20, "C3", "NTLM"),
        row(H, "C3"), row(H + 5, "C4", "NTLM"), row(H + 6, "C5", "NTLM", du="U9@D"),
    ]))
    f = build_features(hourly, warmup_days=0).sort("hour")
    h0, h1 = f.row(0, named=True), f.row(1, named=True)
    assert (h0["n_events"], h0["n_dst"], h0["n_new_dst"]) == (3, 2, 2)
    assert h0["fail_frac"] == pytest.approx(1 / 3)  # weighted by count, not by distinct row
    # Hour 1: C3 was seen in hour 0, so only C4 and C5 are new.
    assert (h1["n_dst"], h1["n_new_dst"]) == (3, 2)
    assert h1["ntlm_frac"] == pytest.approx(2 / 3)
    assert h1["other_user_frac"] == pytest.approx(1 / 3)
    assert h1["n_events_vs_past"] == pytest.approx(3 / (1 + 3))  # past-only

    d = build_day_features(hourly, warmup_days=0).row(0, named=True)
    assert (d["n_events_day"], d["n_dst_day"], d["n_new_dst_day"]) == (6, 4, 4)

    rt = pl.DataFrame({"time": [H + 5], "user": ["U1@D"], "src_comp": ["C1"], "dst_comp": ["C4"]})
    assert attach_labels(f, rt, "hour").sort("hour")["label"].to_list() == [0, 1]


def test_metrics():
    lo, hi = wilson(1, 10)
    assert 0 < lo < 0.1 < hi < 0.5
    scores = pl.DataFrame({
        "score": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0], "label": [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    })
    m = ranking_metrics(scores, ks=(1, 10))
    assert m["at_k"][0]["precision"] == 1.0 and m["at_k"][0]["lift"] == pytest.approx(5.0)
    assert m["at_k"][1]["recall"] == 1.0


def test_ties_are_not_broken_by_row_order():
    # All tied: a row-order sort would always put the positive (row 0) first.
    tied = pl.DataFrame({"score": [1.0] * 1000, "label": [1] + [0] * 999})
    firsts = [ranking_metrics(tied, ks=(1,), seed=s)["at_k"][0]["hits"] for s in range(50)]
    assert sum(firsts) < 5


def test_budget_is_per_day():
    df = pl.DataFrame({
        "day": [1, 1, 1, 2, 2, 2], "score": [3, 2, 1, 3, 2, 1], "label": [0, 1, 0, 0, 0, 1],
    })
    b = {x["budget_per_day"]: x for x in budget_metrics(df, budgets=(1, 2, 3))}
    assert (b[1]["alerts"], b[1]["hits"]) == (2, 0)
    assert b[2]["hits"] == 1 and b[3]["recall"] == 1.0


def test_sampling_is_uniform_and_stable():
    users = [f"U{i}@DOM1" for i in range(20_000)]
    kept = sum(keep_user(u, 10, 0) for u in users)
    assert 1_700 < kept < 2_300
    assert keep_user("U42@DOM1", 10, 0) == keep_user("U42@DOM1", 10, 0)


def test_end_to_end_on_synthetic(tmp_path):
    d = {k: str(tmp_path / k) for k in ("raw", "interim", "processed", "results")}
    base = [f"--{k}={v}" for k, v in d.items()]
    main(base + ["synth", "--users", "150", "--days", "9"])
    main(base + ["compact"])
    hourly = pl.read_parquet(tmp_path / "interim" / "auth_hourly.parquet")
    assert hourly["src_user"].str.contains(r"\$").any()  # computer accounts are kept
    main(base + ["features"])
    main(base + ["score", "--train-days", "5"])
    res = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert set(res) == {"random", "distinct_dst", "first_time_dst", "iforest"}
    for name in ("distinct_dst", "iforest"):
        at10 = next(a for a in res[name]["day"]["at_k"] if a["k"] == 10)
        # The synthetic attack is blatant: both must put most of it in the top 10.
        assert at10["hits"] >= 2, name
    assert res["iforest"]["day"]["positives"] == 3
