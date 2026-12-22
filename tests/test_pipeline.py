import json
import math

import polars as pl
import pytest

from logsentry.cli import main
from logsentry.evaluate import ranking_metrics, wilson
from logsentry.features import attach_labels, build_features
from logsentry.subset import keep_user


def test_features_by_hand():
    H = 3600
    auth = pl.DataFrame({
        "time": [0, 10, 20, H, H + 5, H + 6],
        "src_user": ["U1@D"] * 6,
        "dst_user": ["U1@D"] * 5 + ["U9@D"],
        "src_comp": ["C1"] * 6,
        "dst_comp": ["C2", "C2", "C3", "C3", "C4", "C5"],
        "auth_type": ["Kerberos", "Kerberos", "NTLM", "Kerberos", "NTLM", "NTLM"],
        "logon_type": ["Network"] * 6,
        "orientation": ["LogOn"] * 6,
        "result": ["Success", "Fail", "Success", "Success", "Success", "Success"],
    })
    f = build_features(auth, warmup_days=0).sort("hour")
    h0, h1 = f.row(0, named=True), f.row(1, named=True)
    assert (h0["n_events"], h0["n_dst"], h0["n_new_dst"]) == (3, 2, 2)
    assert h0["fail_frac"] == pytest.approx(1 / 3)
    # Hour 1: C3 was seen in hour 0, so only C4 and C5 are new.
    assert (h1["n_dst"], h1["n_new_dst"]) == (3, 2)
    assert h1["ntlm_frac"] == pytest.approx(2 / 3)
    assert h1["other_user_frac"] == pytest.approx(1 / 3)
    # Past-only ratio: 3 events now vs mean 3 before -> 3 / (1 + 3)
    assert h1["n_events_vs_past"] == pytest.approx(0.75)

    rt = pl.DataFrame({"time": [H + 5], "user": ["U1@D"], "src_comp": ["C1"], "dst_comp": ["C4"]})
    assert attach_labels(f, rt).sort("hour")["label"].to_list() == [0, 1]


def test_wilson_and_lift():
    lo, hi = wilson(1, 10)
    assert 0 < lo < 0.1 < hi < 0.5
    scores = pl.DataFrame({
        "src_user": list("abcdefghij"), "hour": [0] * 10, "day": [0] * 10,
        "score": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0], "label": [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    })
    m = ranking_metrics(scores, "hour", ks=(1, 10))
    assert m["at_k"][0]["precision"] == 1.0 and m["at_k"][0]["lift"] == pytest.approx(5.0)
    assert m["at_k"][1]["recall"] == 1.0


def test_sampling_is_uniform_and_stable():
    users = [f"U{i}@DOM1" for i in range(20_000)]
    kept = sum(keep_user(u, 10, 0) for u in users)
    assert 1_700 < kept < 2_300
    assert keep_user("U42@DOM1", 10, 0) == keep_user("U42@DOM1", 10, 0)


def test_end_to_end_on_synthetic(tmp_path):
    d = {k: str(tmp_path / k) for k in ("raw", "interim", "processed", "results")}
    base = [f"--{k}={v}" for k, v in d.items()]
    main(base + ["synth", "--users", "150", "--days", "9"])
    main(base + ["subset", "--days", "9", "--start-day", "0"])
    meta = json.loads((tmp_path / "interim" / "subset_meta.json").read_text())
    assert meta["users_kept"] == 150  # machine accounts dropped, all humans kept
    main(base + ["features"])
    main(base + ["iforest"])
    metrics = json.loads((tmp_path / "results" / "iforest_metrics.json").read_text())
    day = next(m for m in metrics if m["level"] == "day")
    assert day["positives"] == 3
    at10 = next(a for a in day["at_k"] if a["k"] == 10)
    # The synthetic attack is blatant; the baseline must put most of it in the top 10.
    assert at10["hits"] >= 2 and not math.isnan(at10["lift"])
