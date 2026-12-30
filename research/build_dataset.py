"""
Build research/dataset.csv: one row per fight with the difference of both fighters' histories.

    python research/build_dataset.py <folder with the ufc_*.csv files and espn_odds.csv>
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from odds_data import MANUAL_ODDS_PATH, ODDS_PATH, match_odds, norm_name

COUNTS = {"SIG.STR.": "sig", "TD": "td"}


def clean(path):
    df = pd.read_csv(path)
    for column in df.select_dtypes("object"):
        df[column] = df[column].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def minutes(clock):
    parts = clock.str.split(":", expand=True).apply(pd.to_numeric, errors="coerce")
    return parts[0] + parts[1] / 60


def load_fights(folder):
    """One row per fight, with fighter A first in alphabetical order, and the totals of both."""
    events = clean(f"{folder}/ufc_event_details.csv")
    results = clean(f"{folder}/ufc_fight_results.csv").drop_duplicates(["EVENT", "BOUT"])
    stats = clean(f"{folder}/ufc_fight_stats.csv").dropna(subset=["FIGHTER"])

    for column, name in COUNTS.items():
        pair = stats[column].str.split(" of ", expand=True).apply(pd.to_numeric, errors="coerce")
        stats[f"{name}_landed"], stats[f"{name}_tried"] = pair[0], pair[1]
    stats["ctrl"] = minutes(stats["CTRL"]).fillna(0)
    stats = stats.rename(columns={"KD": "kd", "SUB.ATT": "sub"})
    columns = ["sig_landed", "sig_tried", "td_landed", "td_tried", "ctrl", "kd", "sub"]
    totals = stats.groupby(["EVENT", "BOUT", "FIGHTER"])[columns].sum()

    fights = results.merge(events[["EVENT", "DATE"]], on="EVENT")
    fights["Date"] = pd.to_datetime(fights["DATE"])
    names = fights["BOUT"].str.split(" vs. ", regex=False, expand=True)
    fights["one"], fights["two"] = names[0], names[1]
    # Only the usual formats: the length of a fight is unknown in the others
    full_rounds = fights["TIME FORMAT"].isin(["3 Rnd (5-5-5)", "5 Rnd (5-5-5-5-5)"])
    fights["minutes"] = np.where(full_rounds, (fights["ROUND"].astype(int) - 1) * 5 + minutes(fights["TIME"]), np.nan)
    fights["one_won"] = fights["OUTCOME"].map({"W/L": 1.0, "L/W": 0.0})

    swap = fights["one"].map(norm_name) > fights["two"].map(norm_name)
    fights["Fighter_A_Name"] = np.where(swap, fights["two"], fights["one"])
    fights["Fighter_B_Name"] = np.where(swap, fights["one"], fights["two"])
    fights["Winner_A"] = np.where(swap, 1 - fights["one_won"], fights["one_won"])
    for corner in "AB":
        joined = totals.add_prefix(f"{corner}_")
        fights = fights.merge(joined, left_on=["EVENT", "BOUT", f"Fighter_{corner}_Name"], right_index=True, how="left")
    return fights.sort_values(["Date", "EVENT", "BOUT"]).reset_index(drop=True)


def load_profiles(folder):
    """Birth date, height, reach and stance. Namesakes are left out: they cannot be told apart."""
    raw = clean(f"{folder}/ufc_fighter_tott.csv")
    raw = raw[~raw["FIGHTER"].duplicated(keep=False)].set_index("FIGHTER")
    height = raw["HEIGHT"].str.extract(r"(\d+)' (\d+)").astype(float)
    return pd.DataFrame({
        "born": pd.to_datetime(raw["DOB"], format="%b %d, %Y", errors="coerce"),
        "height": height[0] * 12 + height[1],
        "reach": pd.to_numeric(raw["REACH"].str.replace('"', ""), errors="coerce"),
        "southpaw": (raw["STANCE"] == "Southpaw").astype(float),
    }).to_dict("index")


class History:
    """What is known about a fighter before a fight. Rates are shrunk towards typical UFC values."""

    PRIOR_MINUTES = 15.0
    TYPICAL = {"sig_landed": 3.5, "td_landed": 0.1, "ctrl": 0.2, "kd": 0.02, "sub": 0.03}

    def __init__(self):
        self.elo, self.fights, self.wins, self.streak, self.last = 1500.0, 0, 0.0, 0, None
        self.minutes = 0.0
        self.own = dict.fromkeys(["sig_landed", "sig_tried", "td_landed", "td_tried", "ctrl", "kd", "sub"], 0.0)
        self.against = dict(self.own)

    def features(self, date, profile):
        def rate(source, key):
            return (source[key] + self.TYPICAL[key] * self.PRIOR_MINUTES) / (self.minutes + self.PRIOR_MINUTES)

        def share(source, kind, typical, weight):
            return (source[f"{kind}_landed"] + typical * weight) / (source[f"{kind}_tried"] + weight)

        age = (date - profile["born"]).days / 365.25 if profile and pd.notna(profile["born"]) else np.nan
        return {
            "elo": self.elo, "log_fights": np.log1p(self.fights), "debut": float(self.fights == 0),
            "win_rate": (self.wins + 1) / (self.fights + 2), "streak": np.clip(self.streak, -5, 5),
            "log_idle": np.log((date - self.last).days + 1) if self.last is not None else np.nan,
            **{f"{key}_pm": rate(self.own, key) for key in self.TYPICAL},
            **{f"{key}_pm_against": rate(self.against, key) for key in self.TYPICAL},
            "sig_accuracy": share(self.own, "sig", 0.45, 50), "sig_defence": -share(self.against, "sig", 0.45, 50),
            "td_accuracy": share(self.own, "td", 0.38, 5), "td_defence": -share(self.against, "td", 0.38, 5),
            "age": age, "age_over_33": max(age - 33, 0) if age == age else np.nan,
            "height": profile["height"] if profile else np.nan, "reach": profile["reach"] if profile else np.nan,
            "southpaw": profile["southpaw"] if profile else np.nan,
        }

    def update(self, date, won, expected, length, own, against):
        if not np.isnan(won):
            k = 32 * (1.5 if self.fights < 5 else 1.0)
            self.elo += k * (won - expected)
            self.wins += won
            self.streak = max(self.streak, 0) + 1 if won else min(self.streak, 0) - 1
        self.fights += 1
        self.last = date
        if length == length and not np.isnan(own["sig_landed"]) and not np.isnan(against["sig_landed"]):
            self.minutes += length
            for key in self.own:
                self.own[key] += own[key]
                self.against[key] += against[key]


def build_features(fights, profiles):
    """Feature of A minus feature of B, computed event by event and updated after each event."""
    known, rows = {}, []
    for date, event in fights.groupby("Date", sort=True):
        pending = []
        for fight in event.to_dict("records"):
            a, b = fight["Fighter_A_Name"], fight["Fighter_B_Name"]
            history_a, history_b = known.setdefault(a, History()), known.setdefault(b, History())
            features_a, features_b = (h.features(date, profiles.get(n)) for h, n in ((history_a, a), (history_b, b)))
            rows.append({key: features_a[key] - features_b[key] for key in features_a})
            expected = 1 / (1 + 10 ** ((history_b.elo - history_a.elo) / 400))
            own, against = ({key: fight[f"{corner}_{key}"] for key in history_a.own} for corner in "AB")
            pending += [(history_a, fight["Winner_A"], expected, fight["minutes"], own, against),
                        (history_b, 1 - fight["Winner_A"], 1 - expected, fight["minutes"], against, own)]
        for history, *result in pending:
            history.update(date, *result)
    return pd.DataFrame(rows, index=fights.sort_values("Date", kind="stable").index)


def espn_prices(folder):
    """ESPN prices in the format of manual odds. Live odds are another provider and are left out."""
    odds = pd.read_csv(f"{folder}/espn_odds.csv")
    odds = odds[~odds["provider"].str.contains("Live", case=False)]

    def decimal(side):
        line = odds[f"{side}_ml"].where(odds[f"{side}_ml"].abs() >= 100)
        return pd.Series(np.where(line > 0, 1 + line / 100, 1 + 100 / line.abs()), index=odds.index)

    prices = pd.DataFrame({
        "Fighter_A_Name": odds["home"], "Fighter_B_Name": odds["away"],
        "Date": pd.to_datetime(odds["start"]).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d"),
        "Odds_A": decimal("home"), "Odds_B": decimal("away")})
    # Median across bookmakers
    fight = ["Fighter_A_Name", "Fighter_B_Name", "Date"]
    return prices.dropna().groupby(fight, as_index=False)[["Odds_A", "Odds_B"]].median()


def main(folder):
    fights = load_fights(folder)
    features = build_features(fights, load_profiles(folder))
    fights = fights[["Date", "Fighter_A_Name", "Fighter_B_Name", "Winner_A"]].join(features)
    recent = fights["Date"] >= "2010-03-21"
    fights = fights[recent].reset_index(drop=True)

    source = pd.read_csv(ODDS_PATH, low_memory=False)
    first = match_odds(fights, source, pd.read_csv(MANUAL_ODDS_PATH))
    espn = match_odds(fights, source.iloc[:0], espn_prices(folder))
    both = first["Odds_A"].notna() & espn["Odds_A"].notna()
    implied = [(1 / o["Odds_A"]) / (1 / o["Odds_A"] + 1 / o["Odds_B"]) for o in (first[both], espn[both])]
    print(f"Fights with both sources: {both.sum()}, correlation {np.corrcoef(*implied)[0, 1]:.3f}, "
          f"mean difference {(implied[0] - implied[1]).abs().mean():.3f}")
    fights[["Odds_A", "Odds_B"]] = first.fillna(espn)
    fights["odds_source"] = np.where(first["Odds_A"].notna(), "file", np.where(espn["Odds_A"].notna(), "espn", ""))

    summary = fights.groupby([fights["Date"].dt.year, "odds_source"]).size().unstack(fill_value=0)
    print(summary.tail(6))
    fights = fights.dropna(subset=["Winner_A", "Odds_A", "Odds_B"])
    fights.round(6).to_csv("research/dataset.csv", index=False)
    favourite = ((fights["Odds_A"] < fights["Odds_B"]) == (fights["Winner_A"] == 1))[fights["Odds_A"] != fights["Odds_B"]]
    print(len(fights), "fights. The favourite wins:")
    print(favourite.groupby([fights["Date"].dt.year, fights["odds_source"]]).agg(["mean", "size"]).tail(9).round(3))


if __name__ == "__main__":
    main(sys.argv[1])
