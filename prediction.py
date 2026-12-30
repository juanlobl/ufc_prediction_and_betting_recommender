import joblib
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from betting import cap_event, expected_value, kelly_stake, load_strategy, pick_side

TRAINING_PATH = "data/df_fights_with_odds.csv"
UPCOMING_PATH = "data/upcoming_fights.csv"
MODEL_PATH = "model/xgb_model.json"
COLUMNS_PATH = "model/feature_columns.pkl"

# Identifiers, facts only known after the fight, and the label
NOT_FEATURES = ['Fighter_A_Name', 'Fighter_B_Name', 'Date', 'Referee', 'Location', 'Country', 'N_Rounds',
                'Max_Time', 'Method', 'Round', 'Time', 'Time_format', 'Winner_A', 'fight_id']

PARAM_GRID = {
    'n_estimators': [80, 120],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5],
}

def encode_features(df, columns=None):
    """
    Turn fights into the numeric matrix used by the model.

    Args:
        df (pd.DataFrame): Fights, with Odds_A and Odds_B.
        columns (list, optional): Columns of the trained model. Needed for prediction: a single
            event does not contain every weight class, continent or season.

    Returns:
        pd.DataFrame: Feature matrix.
    """

    X = df.drop(columns=NOT_FEATURES, errors='ignore')
    X = pd.get_dummies(X, columns=["Weight_Class", "Continent", "Season"])
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    # Same treatment of missing history as in the training data (debuts are filled with 0)
    return X.apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)

def fit_model(X, y):
    """
    Fit XGBoost with hyperparameters chosen by temporal cross-validation: each fold is validated
    on fights later than the ones it was trained on. Rows must be sorted by date.
    Log-loss is optimised because the bets depend on the probabilities, not on the predicted winner.
    """

    model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', subsample=0.8,
                              colsample_bytree=0.9, random_state=42, n_jobs=1)
    grid = GridSearchCV(model, PARAM_GRID, scoring='neg_log_loss', cv=TimeSeriesSplit(n_splits=4), n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_

def make_train_model(training_set=None):
    """
    Train the model with all the historical fights and save it with its feature columns.

    Args:
        training_set (pd.DataFrame, optional): Historical fights. Default loads 'data/df_fights_with_odds.csv'.

    Returns:
        bool: True if training and saving were successful.
    """

    if training_set is None:
        training_set = pd.read_csv(TRAINING_PATH)
    training_set = training_set.sort_values("Date", kind="stable")

    X_train = encode_features(training_set)
    model = fit_model(X_train, training_set["Winner_A"])

    model.save_model(MODEL_PATH)
    joblib.dump(list(X_train.columns), COLUMNS_PATH)
    print(f"Model trained with {len(X_train)} fights until {training_set['Date'].max()}.")

    return True

def make_prediction(testing_set=None):
    """
    Generate predictions using the trained XGBoost model.

    Args:
        testing_set (pd.DataFrame, optional): Upcoming fights with Odds_A and Odds_B.
            Default loads 'data/upcoming_fights.csv'.

    Returns:
        pd.DataFrame: A DataFrame containing predicted outcomes and probabilities.
    """

    if testing_set is None:
        testing_set = pd.read_csv(UPCOMING_PATH)

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    X_test = encode_features(testing_set, columns=joblib.load(COLUMNS_PATH))
    y_pred_proba = model.predict_proba(X_test)[:, 1]        # Probability of Fighter A winning

    return pd.DataFrame({
        'Fighter_A_Name': testing_set['Fighter_A_Name'],
        'Fighter_B_Name': testing_set['Fighter_B_Name'],
        'Date': testing_set['Date'],
        'Odds_A': testing_set['Odds_A'].astype(float),
        'Odds_B': testing_set['Odds_B'].astype(float),
        'Winner_A_Predicted': (y_pred_proba > 0.5).astype(int),
        'Winner_A_Probability': y_pred_proba,
        'Winner_B_Probability': 1 - y_pred_proba
    })

def get_odds():
    """
    Retrieve betting odds for each upcoming fight interactively from the user.

    Returns:
        pd.DataFrame: A DataFrame including the upcoming fights and the betting odds entered by the user.
    
    Raises:
        FileNotFoundError: If the file 'data/upcoming_fights.csv' does not exist.
    """
    
    try:
        df_prepared = pd.read_csv("data/upcoming_fights.csv")
    except FileNotFoundError:
        raise FileNotFoundError("The file data/upcoming_fights.csv does not exist.")
    
    df_prepared['Date'] = pd.to_datetime(df_prepared['Date'], errors='coerce')
    df_prepared['Odds_A'], df_prepared['Odds_B'] = None, None
    
    # Loop through each fight and ask the user for betting odds
    for _, row in df_prepared.iterrows():
        print(f"Fight between {row['Fighter_A_Name']} and {row['Fighter_B_Name']} on {row['Date']}")
        while True:
            try:
                # Input validation: odds must be > 1
                odds_a = float(input(f"Enter the betting odds for {row['Fighter_A_Name']}: "))
                odds_b = float(input(f"Enter the betting odds for {row['Fighter_B_Name']}: "))
                if odds_a <= 1 or odds_b <= 1:
                    print("Odds must be greater than 1. Please try again.")
                    continue
                break
            except ValueError:
                print("Invalid input. Please enter numeric values for the odds.")
        
        # Store odds in the DataFrame
        df_prepared.loc[_, 'Odds_A'] = odds_a
        df_prepared.loc[_, 'Odds_B'] = odds_b

    return df_prepared

def make_betting_suggestions(df_with_odds, bankroll=100, strategy=None):
    """
    Generate betting suggestions with fractional Kelly stakes.

    Args:
        df_with_odds (pd.DataFrame): Predicted probabilities and odds for the fights of one event.
        bankroll (float, optional): Total bankroll for bet sizing. Default is 100.
        strategy (dict, optional): Thresholds 'min_ev' and 'min_p'. None means that the backtest
            found no edge over the market, so no bet is suggested.

    Returns:
        pd.DataFrame: The input plus expected values, suggested bet and stake.
    """

    df = df_with_odds.copy()
    p_a, odds_a, odds_b = df['Winner_A_Probability'], df['Odds_A'], df['Odds_B']

    df['Expected_Value_A'] = expected_value(p_a, odds_a)
    df['Expected_Value_B'] = expected_value(1 - p_a, odds_b)
    df['Bet'], df['Bet_EV'], df['Bet_Fighter_A'], df['Stake_Amount'] = 'No Bet', 0.0, 'No Bet', 0.0
    if strategy is None:
        return df

    side = pick_side(p_a, odds_a, odds_b, strategy['min_ev'], strategy['min_p'])
    df['Bet_Fighter_A'] = df['Bet_Fighter_A'].astype(object)
    for value, corner, p in ((1, 'A', p_a), (0, 'B', 1 - p_a)):
        chosen = side == value
        df.loc[chosen, 'Bet'] = df.loc[chosen, f'Fighter_{corner}_Name']
        df.loc[chosen, 'Bet_EV'] = df.loc[chosen, f'Expected_Value_{corner}']
        df.loc[chosen, 'Bet_Fighter_A'] = value
        df.loc[chosen, 'Stake_Amount'] = kelly_stake(p[chosen], df.loc[chosen, f'Odds_{corner}'])
    df['Stake_Amount'] = (cap_event(df['Stake_Amount']) * bankroll).round(2)

    return df

def main(budget = 100):
    """
    Main pipeline to:
        1. Retrieve odds
        2. Generate predictions
        3. Compute betting suggestions
        4. Save results to CSV
    
    Args:
        budget (float, optional): Total budget (bankroll) for betting. Default is 100.
    
    Returns:
        pd.DataFrame: Final DataFrame with all betting suggestions.
    """
        
    print("........................................")
    print(f"Preparing predictions with a budget of {budget}...")

    # Get user-provided betting odds
    df_with_odds = get_odds()
    print("Odds retrieved and merged with predictions successfully.")
    
    # Generate predictions for upcoming fights
    df_predicted = make_prediction(df_with_odds)
    print("Predictions made successfully.")
    
    # Generate betting suggestions using predictions
    strategy = load_strategy()
    df_betting_suggestions = make_betting_suggestions(df_predicted, budget, strategy)
    if strategy is None:
        print("The backtest found no edge over the market: probabilities are shown, but no bet is suggested.")
    else:
        print("Betting suggestions generated successfully.")
    
    # Save the output to CSV for future reference
    df_betting_suggestions.to_csv("data/last_predictions.csv", index=False)
    print("Predictions and betting suggestions saved to data/last_predictions.csv")
    
    return df_betting_suggestions

if __name__ == "__main__":
    main()
