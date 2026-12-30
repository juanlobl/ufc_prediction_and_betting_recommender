"""
Experiment defined in research/PROTOCOL.md.

    python research/experiment.py          # development, 2012-2021: chooses the candidate
    python research/experiment.py --exam   # evaluates the chosen candidate once on 2022-2026
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest import bet_returns, bootstrap_mean, forecast_metrics, log_losses
from betting import implied_probability, pick_side

CHOICE_PATH, EXAM_PATH = "research/choice.json", "research/exam.json"
NOT_FEATURES = ["Date", "Fighter_A_Name", "Fighter_B_Name", "Winner_A", "Odds_A", "Odds_B", "odds_source", "p_market"]
DEVELOPMENT, EXAM = range(2012, 2022), range(2022, 2027)
MIN_EV_GRID = [0, 0.02, 0.05, 0.10]


def fit_logistic(train, c):
    """Ridge logistic regression with the market as offset and no intercept: swapping corners flips the forecast."""
    columns = train.columns.drop(NOT_FEATURES)
    scale = train[columns].std().replace(0, 1)

    def design(df):
        return np.column_stack([(df[columns] / scale).fillna(0), logit(df["p_market"])])

    X, y, offset = design(train), train["Winner_A"].to_numpy(), logit(train["p_market"]).to_numpy()

    def loss(w):
        z = offset + X @ w
        return (np.logaddexp(0, z) - y * z).sum() + w @ w / (2 * c), X.T @ (expit(z) - y) + w / c

    w = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda df: expit(logit(df["p_market"]).to_numpy() + design(df) @ w)


def fit_boosting(train, depth, trees):
    """XGBoost with the market as base margin, trained on both orders of every fight."""
    columns = train.columns.drop(NOT_FEATURES)
    X, y, margin = train[columns], train["Winner_A"], logit(train["p_market"])
    model = xgb.XGBClassifier(max_depth=depth, n_estimators=trees, learning_rate=0.02, subsample=0.8,
                              colsample_bytree=0.8, base_score=0.5, random_state=42, n_jobs=4)
    model.fit(pd.concat([X, -X]), pd.concat([y, 1 - y]), base_margin=pd.concat([margin, -margin]))

    def predict(df):
        m = logit(df["p_market"])
        direct = model.predict_proba(df[columns], base_margin=m)[:, 1]
        mirrored = model.predict_proba(-df[columns], base_margin=-m)[:, 1]
        return (direct + 1 - mirrored) / 2
    return predict


CANDIDATES = {
    **{f"logistic C={c}": (fit_logistic, (c,)) for c in (0.001, 0.01, 0.1)},
    **{f"boosting depth={d} trees={t}": (fit_boosting, (d, t)) for d in (2, 3) for t in (50, 150)},
}


def walk_forward(df, name, years):
    """Probability of A for the fights of `years`, always trained with earlier years."""
    if name.startswith("average: "):
        return np.mean([walk_forward(df, part, years) for part in name.removeprefix("average: ").split(" + ")], axis=0)
    fit, arguments = CANDIDATES[name]
    year = df["Date"].dt.year
    return np.concatenate([fit(df[year < test], *arguments)(df[year == test]) for test in years])


def compare(df, p, min_ev):
    """Forecast and bets of the model against the market."""
    y = df["Winner_A"]
    side = pick_side(p, df["Odds_A"], df["Odds_B"], min_ev, 0)
    return {
        "model": forecast_metrics(y, pd.Series(p, df.index)),
        "market": forecast_metrics(y, df["p_market"]),
        "log_loss_model_minus_market": bootstrap_mean(log_losses(y, p) - log_losses(y, df["p_market"]), df["Date"]),
        "flat_roi": bootstrap_mean(bet_returns(df, side), df["Date"]),
    }


def develop(df):
    test = df[df["Date"].dt.year.isin(DEVELOPMENT)]
    y, predictions = test["Winner_A"], {name: walk_forward(df, name, DEVELOPMENT) for name in CANDIDATES}
    score = {name: float(log_losses(y, p).mean()) for name, p in predictions.items()}
    average = " + ".join(min((n for n in score if n.startswith(kind)), key=score.get) for kind in ("logistic", "boosting"))
    average = f"average: {average}"
    predictions[average] = walk_forward(df, average, DEVELOPMENT)
    score[average] = float(log_losses(y, predictions[average]).mean())

    best = min(score, key=score.get)
    by_ev = {ev: compare(test, predictions[best], ev) for ev in MIN_EV_GRID}
    enough = {ev: r for ev, r in by_ev.items() if r["flat_roi"]["n"] >= 100}
    min_ev = max(enough, key=lambda ev: enough[ev]["flat_roi"]["ci95"][0])
    return {"candidate": best, "min_ev": min_ev, "log_loss": score,
            "market_log_loss": float(log_losses(y, test["p_market"]).mean()), "development": by_ev[min_ev],
            "roi_by_min_ev": {ev: r["flat_roi"] for ev, r in by_ev.items()}}


def examine(df, choice):
    test = df[df["Date"].dt.year.isin(EXAM)]
    p = walk_forward(df, choice["candidate"], EXAM)
    result = compare(test, p, choice["min_ev"])
    difference, roi = result["log_loss_model_minus_market"], result["flat_roi"]
    better = difference["ci95"][1] < 0
    profitable = roi["n"] >= 100 and roi["ci95"][0] > 0
    years = {str(year): compare(group, p[test["Date"].dt.year == year], choice["min_ev"])
             for year, group in test.groupby(test["Date"].dt.year)}
    return {"passed": bool(better and profitable), "better_forecast": bool(better), "profitable": bool(profitable),
            "candidate": choice["candidate"], "min_ev": choice["min_ev"], **result, "by_year": years}


def main():
    df = pd.read_csv("research/dataset.csv", parse_dates=["Date"])
    df["p_market"] = implied_probability(df["Odds_A"], df["Odds_B"])
    if "--exam" in sys.argv:
        if os.path.exists(EXAM_PATH):
            sys.exit(f"The exam has already been used: see {EXAM_PATH}")
        with open(CHOICE_PATH, encoding="utf-8") as file:
            result, path = examine(df, json.load(file)), EXAM_PATH
    else:
        result, path = develop(df[df["Date"].dt.year < EXAM.start]), CHOICE_PATH
    with open(path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
