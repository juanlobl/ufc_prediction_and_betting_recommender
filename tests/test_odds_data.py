import pandas as pd
import pytest

from odds_data import ODDS_PATH, OUTPUT_PATH, build_odds_dataset, favourite_win_rate, match_odds


def fight(a, b, date="2020-01-04", winner_a=1):
    return {"Fighter_A_Name": a, "Fighter_B_Name": b, "Date": pd.Timestamp(date), "Winner_A": winner_a}


def price(f1, f2, o1, o2, date="2020-01-04", source="zewnetrzne", taken="2025-07-27T09:10:07Z"):
    return {"fighter_1": f1, "fighter_2": f2, "odds_1": o1, "odds_2": o2,
            "event_date": date, "source": source, "adding_date": taken}


def odds_of(fights, prices, manual=None):
    result = match_odds(pd.DataFrame(fights), pd.DataFrame(prices), manual)
    return [tuple(row) for row in result.to_numpy()]


@pytest.mark.parametrize("a, b", [("Ana Alba", "Zoe Zas"), ("Zoe Zas", "Ana Alba")])
@pytest.mark.parametrize("f1, f2, o1, o2", [("Ana Alba", "Zoe Zas", 1.2, 4.8), ("Zoe Zas", "Ana Alba", 4.8, 1.2)])
def test_odds_follow_the_fighter_in_any_order(a, b, f1, f2, o1, o2):
    expected = (1.2, 4.8) if a == "Ana Alba" else (4.8, 1.2)
    assert odds_of([fight(a, b)], [price(f1, f2, o1, o2)]) == [expected]


def test_names_and_utc_date_may_differ_slightly():
    fights = [fight("Benoit Saint Denis", "Waldo Cortes Acosta", "2025-09-06")]
    prices = [price("Waldo Cortes-Acosta", "Benoît Saint-Denis", 3.0, 1.4, date="2025-09-07")]
    assert odds_of(fights, prices) == [(1.4, 3.0)]


def test_a_rematch_on_another_date_is_not_used():
    result = match_odds(pd.DataFrame([fight("A", "B")]), pd.DataFrame([price("A", "B", 1.5, 2.6, date="2019-01-04")]))
    assert result.isna().all(axis=None)


def test_in_play_unverifiable_and_absurd_prices_are_ignored():
    day = {"date": "2025-09-06"}
    prices = [
        price("A", "B", 1.7, 2.1, source="Book", taken="2025-09-04T10:00:00Z", **day),
        price("A", "B", 1.8, 2.0, source="Book", taken="2025-09-05T10:00:00Z", **day),    # Last one before the fight
        price("A", "B", 10.0, 1.02, source="Book", taken="2025-09-06T22:30:00Z", **day),  # In-play
        price("A", "B", 9.0, 1.05, source=None, taken=None, **day),                       # Unknown time
        price("A", "B", 1.01, 1.01, source="Other", taken="2025-09-05T10:00:00Z", **day), # Placeholder
    ]
    assert odds_of([fight("A", "B", "2025-09-06")], prices) == [(1.8, 2.0)]


def test_manual_odds_are_matched_by_name_and_only_fill_gaps():
    fights = [fight("A", "B"), fight("C", "D")]
    manual = pd.DataFrame([
        {"Fighter_A_Name": "D", "Fighter_B_Name": "C", "Date": "2020-01-04", "Odds_A": 1.3, "Odds_B": 3.4},
        {"Fighter_A_Name": "A", "Fighter_B_Name": "B", "Date": "2020-01-04", "Odds_A": 1.9, "Odds_B": 1.9},
    ])
    assert odds_of(fights, [price("A", "B", 1.5, 2.6)], manual) == [(1.5, 2.6), (3.4, 1.3)]


def test_draws_and_fights_without_odds_are_left_out():
    fights = pd.DataFrame([fight("A", "B"), fight("C", "D", winner_a=None), fight("E", "F")])
    dataset = build_odds_dataset(fights, pd.DataFrame([price("A", "B", 1.5, 2.6), price("C", "D", 1.5, 2.6)]))
    assert dataset["Fighter_A_Name"].tolist() == ["A"]


def test_crossed_odds_are_rejected():
    fights = pd.DataFrame([fight(f"A{i}", f"B{i}") for i in range(600)])
    with pytest.raises(ValueError, match="crossed"):
        build_odds_dataset(fights, pd.DataFrame([price(f"A{i}", f"B{i}", 4.0, 1.25) for i in range(600)]))


# ---- The published dataset

@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(OUTPUT_PATH)


def test_shevchenko_is_the_favourite_against_cachoeira(dataset):
    row = dataset[(dataset["Date"] == "2018-02-03") & (dataset["Fighter_B_Name"] == "Valentina Shevchenko")].squeeze()
    assert row["Fighter_A_Name"] == "Priscila Cachoeira"
    assert row["Odds_B"] == pytest.approx(1.09, abs=0.01)
    assert row["Odds_A"] == pytest.approx(8.0, abs=0.01)
    assert row["Winner_A"] == 0


def test_the_favourite_wins_about_two_thirds_in_every_period(dataset):
    assert 0.63 < favourite_win_rate(dataset) < 0.70
    by_year = dataset.groupby(dataset["Date"].str[:4]).apply(favourite_win_rate, include_groups=False)
    assert by_year.min() > 0.58


def test_dataset_is_clean(dataset):
    assert not dataset["fight_id"].duplicated().any()
    assert not dataset.isna().any(axis=None)
    assert [c for c in dataset if c.lower().startswith("odds_")] == ["Odds_A", "Odds_B"]
    assert 0.48 < dataset["Winner_A"].mean() < 0.53      # The corner says nothing about the result


def test_every_price_is_the_one_quoted_for_that_fighter(dataset):
    """Independent check: with a single quote in the source, look up each fighter by name."""
    source = pd.read_csv(ODDS_PATH, low_memory=False)
    source = source[source["source"] == "zewnetrzne"]
    quotes = {}
    for f1, f2, o1, o2, date in source[["fighter_1", "fighter_2", "odds_1", "odds_2", "event_date"]].itertuples(index=False):
        quotes[(f1, f2, str(date)[:10])] = o1
        quotes[(f2, f1, str(date)[:10])] = o2
    checked = 0
    for a, b, date, odds_a, odds_b in dataset[["Fighter_A_Name", "Fighter_B_Name", "Date", "Odds_A", "Odds_B"]].itertuples(index=False):
        if (a, b, date) in quotes:
            assert (odds_a, odds_b) == pytest.approx((quotes[(a, b, date)], quotes[(b, a, date)]))
            checked += 1
    assert checked > 5500
