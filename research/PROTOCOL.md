# Can a better model beat the market? Rules fixed before seeing any result

**Data.** Fight statistics from Greco1899/scrape_ufc_stats (whole fights: our own scraper had only
stored round 1), pre-fight odds from `odds_data.py`, and ESPN pre-fight odds where those are missing.

**Development, 2012-2021.** Every candidate is evaluated walk-forward: each year is predicted by a model
trained with earlier years. The candidate with the lowest log-loss is chosen. The minimum EV to bet
(0, 2, 5 or 10 %) is chosen here too, by the lower 95 % limit of the ROI with at least 100 bets.

**Candidates.** All of them start from the market probability and only learn corrections to it:
1. Logistic regression on the market and the differences between fighters, C in {0.001, 0.01, 0.1}.
2. XGBoost with the market as base margin, depth in {2, 3}, trees in {50, 150}, learning rate 0.02.
3. The average of the best of 1 and the best of 2.

Features, as differences between fighters and only from previous fights: Elo, strikes and takedowns per
minute landed and absorbed, accuracy, defence, knockdowns, submissions, control, win rate, streak,
number of fights, inactivity, age, height, reach and stance.

**Exam, 2022-2026.** The chosen candidate, with nothing changed, is evaluated once. It passes only if:
1. its log-loss is lower than the market's, with the whole 95 % interval of the difference below zero; and
2. the ROI of its flat bets is positive, with the whole 95 % interval above zero and at least 100 bets.

Intervals resample whole events. If it fails, the bot is not built. There is no second attempt on the
same exam years: another try would need new fights.
