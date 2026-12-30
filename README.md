# UFC Fights Prediction & Quantitative Betting Recommender

An end-to-end machine learning project that predicts UFC fights and checks, honestly, whether those predictions can beat the betting market. **So far they cannot**, and the app acts accordingly: it shows probabilities and suggests no bets.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](license.txt)
[![Portfolio](https://img.shields.io/badge/Portfolio-juanlobl.github.io-blueviolet.svg)](https://juanlobl.github.io)

---

## 📌 Summary

1. **Data:** scrapes fights and fighter statistics from UFCStats and joins them with historical bookmaker odds by fighter name and date.
2. **Features:** averages of each fighter's previous fights, record, streaks, experience and inactivity, plus the odds.
3. **Model:** XGBoost, tuned with temporal cross-validation on log-loss.
4. **Backtest:** walk-forward, compared with the market and with always betting on the favourite.
5. **App:** a terminal menu to refresh the data, train, predict the next event and track past predictions.

## 📊 Results

Out-of-sample predictions for 5,685 fights, from January 2012 to November 2025. Each year is predicted by a model trained only with earlier years.

| Forecast | Accuracy | AUC | Brier | Log-loss | Calibration error |
|---|---|---|---|---|---|
| Model | 65.6 % | 0.718 | 0.2148 | 0.6184 | 0.024 |
| Market (odds without margin) | **66.1 %** | **0.727** | **0.2112** | **0.6098** | 0.024 |

Lower is better for Brier, log-loss and calibration error. The market is better than the model by 0.0086 of log-loss (95 % CI 0.0050 to 0.0123).

Return of flat one-unit bets, 2013-2025:

| Strategy | Bets | ROI | 95 % CI |
|---|---|---|---|
| Always the favourite | 5,262 | −2.9 % | −4.8 % to −0.9 % |
| Model, every bet with EV > 0 | 3,931 | −5.6 % | −9.8 % to −1.6 % |
| Model, best thresholds of previous years | 1,894 | −2.1 % | −7.2 % to +3.2 % |
| Model, only when previous years prove an edge | 0 | – | – |

**Conclusion:** there is no evidence of an edge over the market. The odds are one of the model's inputs, and what it adds to them is noise. Following it would have lost money.

![Calibration](reports/calibration.png)

An earlier version of this README claimed a 60 % backtested ROI. It was false: the odds of half of the fights were assigned to the wrong fighter, and the simulation included the training years.

### Second attempt with better data

The scraper only stored **round 1** of each fight as if it were the whole fight, so the model above never saw the rest. A second model was built with complete statistics, Elo, age, height and reach, and more odds, under [rules written beforehand](research/PROTOCOL.md):

| | Log-loss, model minus market (95 % CI) | ROI of its bets (95 % CI) |
|---|---|---|
| Development, 2012-2021 | −0.0038 (−0.0076 to +0.0001) | +11.5 % (+4.0 % to +19.5 %), 994 bets |
| **Exam, 2022-2026** | **+0.0006 (−0.0045 to +0.0059)** | **+3.4 % (−8.7 % to +15.6 %)**, 323 bets |

It matched the market but did not beat it, so it failed the exam. The development ROI is optimistic because the settings were chosen on those years. The app still uses the first model.

### How the backtest works

- The betting thresholds (minimum EV and minimum probability) of each year are chosen using only the predictions of previous years, by the lower limit of the 95 % interval of their ROI.
- An edge is considered proven only if that lower limit is above zero. It never was. The app follows the same rule through `model/strategy.json`.
- Confidence intervals come from a bootstrap that resamples whole events.
- Stakes use quarter Kelly, with a cap of 5 % of the bankroll per bet and 20 % per event.

### Known limitations

- Odds are missing for 5 % of the fights between 2010 and 2022, 24 % in 2023-2024 and 74 % in 2025, when in-play or undated prices had to be discarded.
- Up to 2024 there is one price per fight and its exact time is unknown. A real bettor may not have got it.
- The fight statistics used by the app cover only round 1 of each fight.
- Fighters are identified by name, so namesakes share their statistics.
- The statistics end on 22 November 2025. Later events were scraped without them, so predictions need a data refresh first.

---

## 🏗 Workflow

```text
first_webscrape.py / update.py ──► data/all_ufc_data_raw.csv
                                          │ preprocess.py
                                          ▼
                              data/all_ufc_data_processed.csv
                                          │ df_fights_creation.py
                                          ▼
data/UFC_betting_odds.csv ──┐     data/df_fights.csv
data/manual_odds.csv ───────┴──► odds_data.py ◄──┘
                                          │
                                          ▼
                              data/df_fights_with_odds.csv
                                ├──► backtest.py ──► reports/ and model/strategy.json
                                └──► prediction.py ──► model/xgb_model.json
                                                            │
                                                            ▼
                                                    app.py (terminal menu)
```

## 📂 Repository Structure

```text
├── app.py                     # Terminal menu
├── first_webscrape.py         # Initial historical scraper
├── update.py                  # Adds new events and settles past predictions
├── preprocess.py              # Cleaning of the raw data
├── df_fights_creation.py      # One row per fight, with the history of both fighters
├── odds_data.py               # Joins the odds to the fights
├── prediction.py              # Training, prediction and betting suggestions
├── prepare_prediction.py      # Scrapes the next event
├── betting.py                 # EV, Kelly stakes and bet selection
├── backtest.py                # Walk-forward backtest
├── get_results.py             # Metrics of past predictions
├── data/
│   ├── all_ufc_data_raw.csv         # Scraped data, one row per fighter and fight
│   ├── all_ufc_data_processed.csv   # Clean version
│   ├── df_fights.csv                # One row per fight
│   ├── UFC_betting_odds.csv         # Odds by bookmaker
│   ├── manual_odds.csv              # Odds typed in the app
│   └── df_fights_with_odds.csv      # Training dataset (Odds_A, Odds_B)
├── model/                     # Trained model, its columns and the betting strategy
├── reports/                   # Backtest output
├── research/                  # Second attempt: rules, dataset, experiment and exam
├── tests/
└── notebooks/legacy/          # First version, with wrong results
```

## 💻 Terminal menu (`app.py`)

1. **Initial setup:** scrapes everything and builds the datasets from scratch (hours).
2. **Train the prediction model.**
3. **Predict the next event:** scrapes the card, asks for the odds and shows probabilities and, if there is a proven edge, stakes for your budget.
4. **Show the betting suggestions** of the last prediction.
5. **Refresh the data** with new events.
6. **Metrics of past predictions:** accuracy, profit and ROI.
7. **Exit.**

UFCStats blocks automated access at times, so options 1, 3 and 5 may fail. The rest work with the data in the repository.

## 🧮 Expected value

$$\text{EV} = P \times \text{Decimal Odds} - 1$$

A positive EV is only as good as the probability $P$ behind it, which is why the backtest compares the model with the market first.

---

## 🚀 Getting Started

### 1. Prerequisites & Environment Setup
```bash
git clone https://github.com/juanlobl/ufc_prediction_and_betting_recommender.git
cd ufc_prediction_and_betting_recommender

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run

```bash
python app.py                   # Terminal menu
python odds_data.py --rebuild   # Rebuild the datasets from the raw data
python backtest.py              # Repeat the backtest (about a minute)
python -m pytest                # Tests
```

After refreshing the data, run the backtest again before trusting any suggestion.

This is a learning project, not betting advice.

## 📬 Contact & Author

### Juan López Blasco

### [Website](https://juanlobl.github.io/)

### [Linkedin](https://www.linkedin.com/in/juanlobl/)

### Email: juanlb2410@gmail.com
