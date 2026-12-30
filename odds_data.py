"""
Join bookmaker odds to fights and build data/df_fights_with_odds.csv.

    python odds_data.py            # only the odds join
    python odds_data.py --rebuild  # processed + fights + odds, from the raw data

Rules:
- Odds follow the fighter's name, never the position of a row or an alphabetical order.
- Only pre-fight prices: the source also holds in-play odds, which leak the result.
- One pair of columns, Odds_A / Odds_B. Fights without usable odds are left out.
"""

import sys
import unicodedata

import numpy as np
import pandas as pd

ODDS_PATH = "data/UFC_betting_odds.csv"
MANUAL_ODDS_PATH = "data/manual_odds.csv"       # Odds typed by the user in the app
FIGHTS_PATH = "data/df_fights.csv"
OUTPUT_PATH = "data/df_fights_with_odds.csv"

# Historical closing-line file loaded in one batch in July 2025. It has a single price per
# fight, so its adding_date says when it was imported and not when the price was taken.
BATCH_SOURCE = "zewnetrzne"

# Sum of implied probabilities accepted for a real two-way market
MIN_OVERROUND, MAX_OVERROUND = 0.98, 1.20


def norm_name(name):
    """Name without accents, case, spaces or punctuation ('Benoît Saint-Denis' -> 'benoitsaintdenis')."""
    text = unicodedata.normalize("NFKD", str(name))
    return "".join(c for c in text.lower() if c.isascii() and c.isalnum())


def pair_key(name_1, name_2):
    """Key of a match-up that does not depend on the order of the fighters."""
    return "|".join(sorted([norm_name(name_1), norm_name(name_2)]))


def parse_dates(dates):
    """Parse a column that may mix 'YYYY-MM-DD' and 'YYYY-MM-DD HH:MM:SS'."""
    return pd.to_datetime(dates, format="mixed").dt.normalize()


def _orient(df, name_1, name_2, odds_1, odds_2):
    """Add 'pair', 'odds_first' and 'odds_second', where 'first' is the first name inside 'pair'."""
    first, second = df[name_1].map(norm_name), df[name_2].map(norm_name)
    in_order = first <= second
    return df.assign(
        pair=np.where(in_order, first + "|" + second, second + "|" + first),
        odds_first=np.where(in_order, df[odds_1], df[odds_2]),
        odds_second=np.where(in_order, df[odds_2], df[odds_1]),
    )


def _valid_market(df):
    overround = 1 / df["odds_first"] + 1 / df["odds_second"]
    return df[(df["odds_first"] > 1) & (df["odds_second"] > 1) & overround.between(MIN_OVERROUND, MAX_OVERROUND)]


def _attach(fights, odds):
    """
    Match odds rows to fights by pair of fighters and date.
    One day of tolerance: the odds feed uses UTC dates and UFCStats the local ones.
    """
    left = fights[["Fighter_A_Name", "Fighter_B_Name", "Date"]].copy()
    left["row"] = np.arange(len(fights))
    left["pair"] = [pair_key(a, b) for a, b in zip(left["Fighter_A_Name"], left["Fighter_B_Name"])]
    merged = left.merge(odds, on="pair")
    return merged[(merged["odds_date"] - merged["Date"]).abs() <= pd.Timedelta(days=1)]


def match_odds(fights, odds, manual=None):
    """
    Pre-fight odds for each fight.

    Args:
        fights (pd.DataFrame): Fighter_A_Name, Fighter_B_Name and Date (datetime).
        odds (pd.DataFrame): Raw content of UFC_betting_odds.csv.
        manual (pd.DataFrame, optional): Odds typed by the user, used only when the source has none.

    Returns:
        pd.DataFrame: Odds_A and Odds_B with the index of `fights` (NaN when there are no odds).
    """
    odds = odds.dropna(subset=["fighter_1", "fighter_2", "odds_1", "odds_2", "event_date"])
    odds = _valid_market(_orient(odds, "fighter_1", "fighter_2", "odds_1", "odds_2"))
    odds = odds.assign(
        odds_date=parse_dates(odds["event_date"]),
        taken=pd.to_datetime(odds["adding_date"], format="mixed", utc=True).dt.tz_localize(None),
    )
    odds = _attach(fights, odds[["pair", "odds_first", "odds_second", "odds_date", "taken", "source"]])

    # Prices taken on the day of the fight may be in-play, and those without a timestamp cannot be checked
    day = odds[["odds_date", "Date"]].min(axis=1)
    odds = odds[(odds["source"] == BATCH_SOURCE) | (odds["taken"] < day)]

    # Last pre-fight price of each bookmaker, then the median across bookmakers
    last = odds.sort_values("taken", kind="stable").groupby(["row", "source"]).tail(1)
    prices = last.groupby("row")[["odds_first", "odds_second"]].median()

    if manual is not None and len(manual):
        typed = _valid_market(_orient(manual, "Fighter_A_Name", "Fighter_B_Name", "Odds_A", "Odds_B"))
        typed = typed.assign(odds_date=parse_dates(typed["Date"]))
        typed = _attach(fights, typed[["pair", "odds_first", "odds_second", "odds_date"]])
        prices = prices.combine_first(typed.groupby("row")[["odds_first", "odds_second"]].last())

    prices = prices.reindex(np.arange(len(fights)))
    a_is_first = np.array([
        norm_name(a) <= norm_name(b) for a, b in zip(fights["Fighter_A_Name"], fights["Fighter_B_Name"])
    ], dtype=bool)
    first, second = prices["odds_first"].to_numpy(), prices["odds_second"].to_numpy()
    return pd.DataFrame(
        {"Odds_A": np.where(a_is_first, first, second), "Odds_B": np.where(a_is_first, second, first)},
        index=fights.index,
    )


def favourite_win_rate(df):
    """Share of fights won by the fighter with the lower odds. About 65 % in MMA; near 50 % means crossed odds."""
    decided = df[df["Odds_A"] != df["Odds_B"]]
    return ((decided["Odds_A"] < decided["Odds_B"]) == (decided["Winner_A"] == 1)).mean()


def build_odds_dataset(fights, odds, manual=None):
    """Fights with a winner and pre-fight odds, one row per fight, sorted by date."""
    fights = fights.copy()
    fights["Date"] = parse_dates(fights["Date"])
    fights["fight_id"] = [
        f"{pair_key(a, b)}|{date:%Y-%m-%d}"
        for a, b, date in zip(fights["Fighter_A_Name"], fights["Fighter_B_Name"], fights["Date"])
    ]
    fights[["Odds_A", "Odds_B"]] = match_odds(fights, odds, manual)
    fights = fights.dropna(subset=["Winner_A", "Odds_A", "Odds_B"]).astype({"Winner_A": int})

    if fights["fight_id"].duplicated().any():
        raise ValueError("Duplicated fights in the dataset")
    rate = favourite_win_rate(fights)
    if len(fights) > 500 and rate < 0.58:
        raise ValueError(f"The favourite wins only {rate:.1%} of the fights: the odds look crossed")
    return fights.sort_values(["Date", "fight_id"]).reset_index(drop=True)


def main():
    """Rebuild data/df_fights_with_odds.csv from the files on disk."""
    try:
        manual = pd.read_csv(MANUAL_ODDS_PATH)
    except FileNotFoundError:
        manual = None
    dataset = build_odds_dataset(pd.read_csv(FIGHTS_PATH), pd.read_csv(ODDS_PATH, low_memory=False), manual)
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"{len(dataset)} fights with odds saved to '{OUTPUT_PATH}'. "
          f"The favourite wins {favourite_win_rate(dataset):.1%}.")
    return dataset


if __name__ == "__main__":
    if "--rebuild" in sys.argv:
        from df_fights_creation import main as fights_main
        from preprocess import main as preprocess_main
        preprocess_main()
        fights_main()
    main()
