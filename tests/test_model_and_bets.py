import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import backtest
from conftest import ROOT
from betting import MAX_EVENT_STAKE, MAX_STAKE, implied_probability, kelly_stake, load_strategy, pick_side
from df_fights_creation import build_df_fights
from get_results import calculate_results
from prediction import encode_features, make_betting_suggestions, make_prediction
from prepare_prediction import fighter_historical_stats
from update import append_unique, calculate_winner_a


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv("data/df_fights_with_odds.csv")


def test_kelly_stake():
    assert kelly_stake(0.5, 2.0) == 0                                   # No edge, no bet
    assert kelly_stake(0.3, 2.0) == 0
    assert kelly_stake(0.55, 2.0) == pytest.approx(0.25 * 0.10)
    assert kelly_stake(0.9, 3.0) == MAX_STAKE


def test_implied_probability_removes_the_margin():
    assert implied_probability(1.9, 1.9) == pytest.approx(0.5)
    assert implied_probability(1.25, 4.0) + implied_probability(4.0, 1.25) == pytest.approx(1)


def predictions(p_a, odds_a, odds_b):
    n = len(p_a)
    return pd.DataFrame({"Fighter_A_Name": [f"A{i}" for i in range(n)], "Fighter_B_Name": [f"B{i}" for i in range(n)],
                         "Date": "2020-01-04", "Winner_A_Probability": p_a, "Winner_B_Probability": 1 - np.array(p_a),
                         "Odds_A": odds_a, "Odds_B": odds_b})


def test_suggestions():
    df = predictions([0.7, 0.2, 0.5], [2.0, 1.5, 1.9], [1.9, 2.6, 1.9])
    assert (make_betting_suggestions(df, 1000, None)["Stake_Amount"] == 0).all()
    result = make_betting_suggestions(df, 1000, {"min_ev": 0, "min_p": 0.5})
    assert result["Bet"].tolist() == ["A0", "B1", "No Bet"]
    assert result["Stake_Amount"].tolist() == [50, 50, 0]
    many = make_betting_suggestions(predictions([0.7] * 10, [2.0] * 10, [1.9] * 10), 1000, {"min_ev": 0, "min_p": 0})
    assert many["Stake_Amount"].sum() == pytest.approx(1000 * MAX_EVENT_STAKE)


def test_strategy_without_edge_means_no_bets(tmp_path):
    assert load_strategy(tmp_path / "missing.json") is None
    (tmp_path / "s.json").write_text('{"has_edge": false, "min_ev": 0, "min_p": 0.5}')
    assert load_strategy(tmp_path / "s.json") is None


def test_one_event_is_encoded_like_the_training_data(dataset):
    """A single event has one continent and one season, and their columns must survive."""
    X = encode_features(dataset)
    event = dataset[dataset["Date"] == dataset["Date"].max()]
    pd.testing.assert_frame_equal(encode_features(event, X.columns), X.loc[event.index])
    assert not {"Winner_A", "Round", "Time"} & set(X.columns)


def test_prediction_with_the_saved_model(dataset):
    event = dataset[dataset["Date"] == dataset["Date"].max()]
    assert make_prediction(event)["Winner_A_Probability"].between(0, 1).all()


def test_upcoming_features_match_the_training_features(dataset):
    processed = pd.read_csv("data/all_ufc_data_processed.csv")
    for _, row in dataset.sample(25, random_state=0).iterrows():
        for corner in "AB":
            stats = fighter_historical_stats(row[f"Fighter_{corner}_Name"], row["Date"], processed)
            for name, value in stats.items():
                assert (value or 0) == pytest.approx(row[f"Fighter_{corner}_{name}"]), name


def test_features_use_only_past_fights():
    processed = pd.read_csv("data/all_ufc_data_processed.csv")
    processed = processed[processed["Date"] <= "2002-12-31"]
    full = build_df_fights(processed)
    past = build_df_fights(processed[processed["Date"] <= "2000-12-31"])
    pd.testing.assert_frame_equal(full.iloc[:len(past)], past, check_dtype=False)


def simulated_market(seed, bias=0.0, n=6000):
    """Market with fair prices plus margin. `bias` is how much better than the market the model is."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, n)
    market = np.clip(p + rng.normal(0, bias, n), 0.05, 0.95)
    return pd.DataFrame({
        "Date": pd.to_datetime("2012-01-01") + pd.to_timedelta(np.arange(n) // 12 * 7, unit="D"),
        "p_model": p, "Odds_A": 0.96 / market, "Odds_B": 0.96 / (1 - market),
        "Winner_A": (rng.uniform(size=n) < p).astype(int)})


def test_backtest_finds_a_real_edge_and_rejects_a_missing_one():
    informed = simulated_market(0, bias=0.15)
    assert backtest.has_edge(backtest.choose_thresholds(informed))
    _, gated, _ = backtest.threshold_strategy(informed)
    assert backtest.bootstrap_mean(backtest.bet_returns(informed, gated), informed["Date"])["ci95"][0] > 0
    assert not backtest.has_edge(backtest.choose_thresholds(simulated_market(0)))


def test_thresholds_never_look_at_the_same_year_or_later():
    df = simulated_market(1, bias=0.15)
    changed = df.copy()
    late = changed["Date"].dt.year >= 2015
    changed.loc[late, "Winner_A"] = 1 - changed.loc[late, "Winner_A"]
    original, after = backtest.threshold_strategy(df)[2], backtest.threshold_strategy(changed)[2]
    assert all(original[year] == after[year] for year in range(2013, 2016))
    assert original[2016] != after[2016]


def test_walk_forward_trains_only_with_earlier_years(monkeypatch, dataset):
    df = dataset.assign(Date=pd.to_datetime(dataset["Date"]))
    seen = []

    class Model:
        def predict_proba(self, X):
            seen[-1] += (df["Date"][X.index].dt.year.min(),)
            return np.full((len(X), 2), 0.5)

    def fake_fit(X, y):
        seen.append((df["Date"][X.index].dt.year.max(),))
        return Model()

    monkeypatch.setattr(backtest, "fit_model", fake_fit)
    backtest.walk_forward(df)
    assert seen and all(train < test for train, test in seen)


def test_results_are_settled_by_name_and_date(tmp_path):
    fights = pd.DataFrame([
        {"Fighter_A_Name": "A", "Fighter_B_Name": "B", "Date": "2020-01-04", "Winner_A": 1},
        {"Fighter_A_Name": "C", "Fighter_B_Name": "D", "Date": "2020-01-04", "Winner_A": None},
        {"Fighter_A_Name": "E", "Fighter_B_Name": "F", "Date": "2019-01-04", "Winner_A": 1}])
    typed = pd.DataFrame({"Fighter_A_Name": ["B", "C", "E"], "Fighter_B_Name": ["A", "D", "F"], "Date": "2020-01-04 00:00:00"})
    settled = calculate_winner_a(typed, fights)
    assert settled["Fighter_A_Name"].tolist() == ["B", "C"]              # E-F is a rematch still pending
    assert settled["Winner_A"].iloc[0] == 0 and pd.isna(settled["Winner_A"].iloc[1])
    path = tmp_path / "history.csv"
    append_unique(path, settled)
    append_unique(path, settled)
    assert len(pd.read_csv(path)) == 2


def test_metrics_of_past_predictions(tmp_path, monkeypatch, capsys):
    (tmp_path / "data").mkdir()
    suggestions = make_betting_suggestions(
        predictions([0.7, 0.2, 0.5], [2.0, 1.5, 1.9], [1.9, 2.6, 1.9]), 1000, {"min_ev": 0, "min_p": 0.5})
    suggestions.assign(Winner_A_Predicted=[1, 0, 1], Winner_A=[1, 1, 1]).to_csv(
        tmp_path / "data/historical_predictions.csv", index=False)
    monkeypatch.chdir(tmp_path)
    calculate_results()
    output = capsys.readouterr().out
    assert "Accuracy: 66.67%" in output and "Total profit: 0.00" in output


@pytest.mark.parametrize("module", ["prediction", "preprocess", "app"])
def test_modules_import_without_data_files(module, tmp_path):
    code = f"import sys; sys.path.insert(0, sys.argv[1]); import {module}"
    subprocess.run([sys.executable, "-c", code, ROOT], cwd=tmp_path, check=True)
