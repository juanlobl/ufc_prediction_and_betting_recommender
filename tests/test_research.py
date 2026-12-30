import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
from build_dataset import build_features, load_fights
from experiment import CANDIDATES, NOT_FEATURES, implied_probability


def fake_fights(n=300, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"F{i:02d}" for i in range(30)]
    rows = []
    for i in range(n):
        a, b = sorted(rng.choice(names, 2, replace=False))
        row = {"Date": pd.Timestamp("2015-01-03") + pd.Timedelta(days=7 * (i // 10)), "Fighter_A_Name": a,
               "Fighter_B_Name": b, "Winner_A": float(rng.integers(2)), "minutes": 15.0}
        for corner in "AB":
            row |= {f"{corner}_sig_tried": 80, f"{corner}_sig_landed": rng.integers(10, 80), f"{corner}_td_tried": 4,
                    f"{corner}_td_landed": rng.integers(4), f"{corner}_ctrl": 2, f"{corner}_kd": 0, f"{corner}_sub": 0}
        rows.append(row)
    return pd.DataFrame(rows)


def test_features_do_not_see_their_own_event_or_the_future():
    fights = fake_fights()
    changed = fights.copy()
    late = changed["Date"] >= "2015-05-01"
    changed.loc[late, "Winner_A"] = 1 - changed.loc[late, "Winner_A"]
    changed.loc[late, ["A_sig_landed", "B_sig_landed"]] = 5
    before, after = build_features(fights, {}), build_features(changed, {})
    until = fights["Date"] <= fights.loc[late, "Date"].min()
    pd.testing.assert_frame_equal(before[until], after[until])
    assert not before.equals(after)


def test_forecasts_do_not_depend_on_the_corner():
    df = pd.read_csv("research/dataset.csv", parse_dates=["Date"])
    df["p_market"] = implied_probability(df["Odds_A"], df["Odds_B"])
    train, test = df.iloc[:1500], df.iloc[1500:1600]
    mirrored = test.copy()
    columns = test.columns.drop(NOT_FEATURES)
    mirrored[columns], mirrored["p_market"] = -test[columns], 1 - test["p_market"]
    for fit, arguments in CANDIDATES.values():
        predict = fit(train, *arguments)
        np.testing.assert_allclose(predict(test), 1 - predict(mirrored), atol=1e-5)
