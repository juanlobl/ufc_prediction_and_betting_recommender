"""
Walk-forward backtest against the market.

    python backtest.py

Every test year is predicted by a model trained only with earlier years, and the betting
thresholds of a year are chosen only with the predictions of earlier years.
Writes reports/backtest.json, reports/backtest_predictions.csv, reports/calibration.png
and model/strategy.json, which tells the app whether there is anything worth betting on.
"""

import json
import os
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from betting import STRATEGY_PATH, cap_event, implied_probability, kelly_stake, pick_side
from odds_data import favourite_win_rate
from prediction import TRAINING_PATH, encode_features, fit_model

FIRST_TEST_YEAR = 2012                                  # Two years of odds before the first test
MIN_EV_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
MIN_P_GRID = [0.0, 0.35, 0.5, 0.6]
MIN_PAST_BETS = 100                                     # Evidence needed to trust a pair of thresholds
N_BOOTSTRAP = 5000


def walk_forward(df):
    """Out-of-sample probability of A for every fight from FIRST_TEST_YEAR on."""
    years = df["Date"].dt.year
    X = encode_features(df)
    p = pd.Series(np.nan, index=df.index)
    for year in range(FIRST_TEST_YEAR, years.max() + 1):
        train, test = years < year, years == year
        if test.any():
            p[test] = fit_model(X[train], df.loc[train, "Winner_A"]).predict_proba(X[test])[:, 1]
    return p


def bet_returns(df, side):
    """Profit of one unit on each chosen side (NaN when there is no bet)."""
    won = side == df["Winner_A"]
    odds = np.where(side == 1, df["Odds_A"], df["Odds_B"])
    return pd.Series(np.where(side == -1, np.nan, np.where(won, odds - 1, -1.0)), index=df.index)


def bootstrap_mean(values, events, seed=0):
    """Mean and 95 % interval, resampling whole events because their fights are not independent."""
    values = pd.Series(np.asarray(values), index=np.asarray(events)).dropna()
    if values.empty:
        return {"n": 0, "mean": None, "ci95": None}
    grouped = values.groupby(level=0).agg(["sum", "size"]).to_numpy(dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(grouped), (N_BOOTSTRAP, len(grouped)))
    totals = grouped[draws].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return {"n": len(values), "mean": float(values.mean()), "ci95": [float(low), float(high)]}


def choose_thresholds(past):
    """
    Best thresholds on past out-of-sample predictions, ranked by the lower 95 % limit of the ROI.

    Returns:
        dict or None: min_ev, min_p, bets, roi and roi_low, or None without enough bets.
    """
    options = []
    for min_ev, min_p in product(MIN_EV_GRID, MIN_P_GRID):
        profit = bet_returns(past, pick_side(past["p_model"], past["Odds_A"], past["Odds_B"], min_ev, min_p)).dropna()
        if len(profit) >= MIN_PAST_BETS:
            low = profit.mean() - 1.96 * profit.std() / np.sqrt(len(profit))
            options.append({"min_ev": min_ev, "min_p": min_p, "bets": len(profit),
                            "roi": float(profit.mean()), "roi_low": float(low)})
    return max(options, key=lambda option: option["roi_low"], default=None)


def has_edge(option):
    """There is an edge only if the ROI on past data is above zero with 95 % confidence."""
    return option is not None and option["roi_low"] > 0


def threshold_strategy(df):
    """
    Sides picked year by year with thresholds chosen on earlier years.

    Returns:
        tuple: sides betting every year with the best past thresholds, sides betting only in
        the years when the past showed an edge, and the thresholds of each year.
    """
    years = df["Date"].dt.year
    always, gated, chosen = np.full(len(df), -1), np.full(len(df), -1), {}
    for year in sorted(years.unique())[1:]:
        option = choose_thresholds(df[years < year])
        if option is None:
            continue
        now = (years == year).to_numpy()
        side = pick_side(df.loc[now, "p_model"], df.loc[now, "Odds_A"], df.loc[now, "Odds_B"],
                         option["min_ev"], option["min_p"])
        always[now] = side
        if has_edge(option):
            gated[now] = side
        chosen[int(year)] = option
    return always, gated, chosen


def simulate_bankroll(df, side):
    """Final bankroll and maximum drawdown starting from 1, with the stakes of the app."""
    bankroll, peak, drawdown = 1.0, 1.0, 0.0
    p = np.where(side == 1, df["p_model"], 1 - df["p_model"])
    odds = np.where(side == 1, df["Odds_A"], df["Odds_B"])
    stakes = pd.Series(np.where(side == -1, 0.0, kelly_stake(p, odds)), index=df.index)
    profit = bet_returns(df, side).fillna(0)
    for _, event in stakes.groupby(df["Date"]):
        bankroll *= 1 + (cap_event(event) * profit[event.index]).sum()
        peak = max(peak, bankroll)
        drawdown = max(drawdown, 1 - bankroll / peak)
    return {"final_bankroll": float(bankroll), "max_drawdown": float(drawdown)}


def log_losses(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration_table(y, p, bins=10):
    """Predicted against observed frequency in bins with the same number of fights."""
    data = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    table = data.groupby(pd.qcut(data["p"], bins, duplicates="drop"), observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return table.reset_index(drop=True)


def forecast_metrics(y, p):
    table = calibration_table(y, p)
    return {
        "accuracy": float(((p > 0.5) == (y == 1)).mean()),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(((p - y) ** 2).mean()),
        "log_loss": float(log_losses(y, p).mean()),
        "calibration_error": float(((table["predicted"] - table["observed"]).abs() * table["n"]).sum() / table["n"].sum()),
    }


def plot_calibration(df, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="Perfect calibration")
    for column, label, color in (("p_market", "Market without margin", "#D55E00"), ("p_model", "Model", "#0072B2")):
        table = calibration_table(df["Winner_A"], df[column])
        ax.plot(table["predicted"], table["observed"], marker="o", color=color, label=label)
    ax.set(xlabel="Predicted probability", ylabel="Observed win rate", xlim=(0, 1), ylim=(0, 1),
           title=f"Out-of-sample calibration, {df['Date'].dt.year.min()}-{df['Date'].dt.year.max()}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(df):
    """Run the whole backtest. Returns the out-of-sample predictions, the report and the strategy."""
    df = df.assign(p_model=walk_forward(df), p_market=implied_probability(df["Odds_A"], df["Odds_B"]))
    df = df.dropna(subset=["p_model"]).reset_index(drop=True)
    y, events = df["Winner_A"], df["Date"]
    always, gated, chosen = threshold_strategy(df)
    favourite = np.where(df["Odds_A"] < df["Odds_B"], 1, np.where(df["Odds_B"] < df["Odds_A"], 0, -1))

    # Thresholds need past predictions, so the strategies are compared over the years that have them
    betting = (events.dt.year >= min(chosen)).to_numpy()
    any_ev = pick_side(df["p_model"], df["Odds_A"], df["Odds_B"], 0, 0)
    strategies = {
        "favourite": favourite,
        "model_ev_above_0": any_ev,
        "model_past_thresholds": always,
        "model_only_with_proven_edge": gated,
    }
    difference = log_losses(y, df["p_model"]) - log_losses(y, df["p_market"])
    report = {
        "test_period": [str(events.min().date()), str(events.max().date())],
        "betting_period_start": int(min(chosen)),
        "fights": len(df),
        "favourite_win_rate": float(favourite_win_rate(df)),
        "forecast": {"model": forecast_metrics(y, df["p_model"]), "market": forecast_metrics(y, df["p_market"])},
        "log_loss_model_minus_market": bootstrap_mean(difference, events),
        "flat_stake_roi": {name: bootstrap_mean(bet_returns(df[betting], side[betting]), events[betting])
                           for name, side in strategies.items()},
        "kelly_bankroll": {name: simulate_bankroll(df[betting], strategies[name][betting])
                           for name in ("model_ev_above_0", "model_past_thresholds", "model_only_with_proven_edge")},
        "thresholds_by_year": chosen,
    }

    # Thresholds for future events: same rule, with every out-of-sample prediction available
    option = choose_thresholds(df)
    strategy = {"has_edge": has_edge(option), **(option or {}), "evaluated_until": str(events.max().date())}
    df = df.assign(side_past_thresholds=always)
    columns = ["Date", "Fighter_A_Name", "Fighter_B_Name", "Odds_A", "Odds_B", "Winner_A",
               "p_model", "p_market", "side_past_thresholds"]
    return df[columns], report, strategy


def main():
    dataset = pd.read_csv(TRAINING_PATH, parse_dates=["Date"])
    predictions, report, strategy = run(dataset)

    os.makedirs("reports", exist_ok=True)
    predictions.round(6).to_csv("reports/backtest_predictions.csv", index=False)
    plot_calibration(predictions, "reports/calibration.png")
    for path, content in (("reports/backtest.json", report), (STRATEGY_PATH, strategy)):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(content, file, indent=2)
            file.write("\n")

    print(json.dumps({key: value for key, value in report.items() if key != "thresholds_by_year"}, indent=2))
    print("Strategy for the app:", strategy)


if __name__ == "__main__":
    main()
