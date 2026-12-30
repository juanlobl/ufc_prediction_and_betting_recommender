# Legacy notebooks: do not use these results

Kept as a record of the first version. Their numbers (including ROIs of 60 % to 340 %) are wrong:

- The odds of about half of the fights were assigned to the wrong fighter.
- The simulation bet on the same years used to train the model, and picked the thresholds on those same bets.

`odds_data.py` and `backtest.py` replace them. The notebooks are not meant to be run again:
the old versions overwrote files in `data/`.
