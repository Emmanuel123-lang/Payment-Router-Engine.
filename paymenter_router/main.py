# SYNTHETIC DATA GENERATION ENGINE
from faker import Faker
import pandas as pd
import numpy as np
import uuid
from datetime import datetime


def generate_transactions(n=1000):
    np.random.seed(42)
    fake = Faker()

    start = datetime(2025, 1, 1)
    end = datetime(2025, 12, 31)

    transactions = pd.DataFrame({
        'transaction_id': [uuid.uuid4() for _ in range(n)],
        'timestamp': [fake.date_time_between(start_date=start, end_date=end) for _ in range(n)],
        'amount': np.round(np.random.exponential(scale=200, size=n), 2),
        'currency': np.random.choice(['USD', 'GBP', 'EUR', 'NGN'], size=n),
        'merchant_category': np.random.choice(
            ['Retail', 'E-Commerce', 'Travel', 'Food & Beverages'], size=n),
        'route': np.random.choice(
            ['Processor A', 'Processor B', 'Processor C'], size=n),
        'latency_ms': np.random.normal(loc=200, scale=50, size=n),
        'approval_status': np.random.choice([0, 1], size=n, p=[0.1, 0.9])
    })

    # Ensure timestamp is datetime
    transactions['timestamp'] = pd.to_datetime(transactions['timestamp'])

    # TIME FEATURES (Helps detect peak congestion)

    transactions['hour'] = transactions['timestamp'].dt.hour
    transactions['day_of_week'] = transactions['timestamp'].dt.dayofweek
    transactions['is_weekend'] = transactions['day_of_week'].isin([5, 6]).astype(int)

    # Define peak hours (e.g., lunch & evening shopping periods)
    transactions['is_peak_hour'] = transactions['hour'].isin(
        [11, 12, 13, 18, 19, 20, 21]).astype(int)

    # NETWORK / PROCESSOR CONGESTION FEATURES

    transactions['network_load'] = np.random.uniform(0.3, 1.0, size=n)
    transactions['processor_queue_depth'] = np.random.randint(1, 100, size=n)

    # Simulated congestion score
    transactions['congestion_score'] = (
            transactions['network_load'] * 0.6 +
            (transactions['processor_queue_depth'] / 100) * 0.4
    )

    # ROUTING COST FEATURES

    route_costs = {
        'Processor A': 0.30,
        'Processor B': 0.25,
        'Processor C': 0.35
    }

    transactions['route_cost'] = transactions['route'].map(route_costs)

    # Cost affected by congestion
    transactions['dynamic_cost'] = (
            transactions['route_cost'] *
            (1 + transactions['congestion_score'])
    )

    # SETTLEMENT & RELIABILITY FEATURES

    transactions['historical_avg_latency'] = (
        transactions.groupby('route')['latency_ms']
        .transform(lambda x: x.expanding().mean())
    )

    transactions['historical_success_rate'] = (
        transactions.groupby('route')['approval_status']
        .transform(lambda x: x.expanding().mean())
    )

    # Simulated settlement time
    transactions['settlement_time_seconds'] = np.random.normal(
        loc=30, scale=10, size=n)

    # Settlement success flag
    transactions['settlement_success'] = np.random.choice(
        [0, 1], size=n, p=[0.05, 0.95])

    # ERROR INFORMATION

    error_codes = ['timeout', 'invalid_credentials', 'network_failure', 'none']
    transactions['error_code'] = np.random.choice(
        error_codes, size=n, p=[0.02, 0.01, 0.02, 0.95])

    return transactions

    # DATASET INGESTION AND CONVERSION TO XGBoost DATA-TYPES


import pandas as pd
from sklearn.preprocessing import LabelEncoder


def prepare_for_xgboost_full(transactions, drop_columns=None):
    """
    Convert a raw dataset into XGBoost-compatible numeric format.

    Parameters:
        transactions (pd.DataFrame): Raw dataset
        drop_columns (list): List of columns to drop (optional)

    Returns:
        pd.DataFrame: XGBoost-ready numeric dataset
    """

    transactions = transactions.copy()

    # Drop specified columns (like IDs)
    if drop_columns:
        transactions.drop(columns=drop_columns, inplace=True, errors='ignore')

    # Convert datetime to numeric features
    datetime_cols = transactions.select_dtypes(include='datetime64[ns]').columns

    # Create new features for each datetime column
    for col in datetime_cols:
        transactions[col] = pd.to_datetime(transactions[col], errors='coerce')
        transactions[f'{col}_hour'] = transactions[col].dt.hour
        transactions[f'{col}_day_of_month'] = transactions[col].dt.day
        transactions[f'{col}_weekday'] = transactions[col].dt.weekday
        transactions[f'{col}_month'] = transactions[col].dt.month
        transactions[f'{col}_year'] = transactions[col].dt.year
        transactions[f'{col}_day_of_year'] = transactions[col].dt.dayofyear
        transactions[f'{col}_is_weekend'] = transactions[col].dt.weekday.isin([5, 6]).astype(int)

    # Convert boolean columns to integers
    bool_cols = transactions.select_dtypes(include='bool').columns
    transactions[bool_cols] = transactions[bool_cols].astype(int)

    # Encode object / categorical columns
    obj_cols = transactions.select_dtypes(include='object').columns
    for col in obj_cols:
        if transactions[col].nunique() <= 10:
            le = LabelEncoder()
            transactions[col] = le.fit_transform(transactions[col].astype(str))
        else:
            transactions = pd.get_dummies(transactions, columns=[col], drop_first=True)

    # Ensure all remaining columns are numeric
    for col in transactions.columns:
        if transactions[col].dtype not in [int, float]:
            transactions[col] = pd.to_numeric(transactions[col], errors='coerce')

    # Fill any NaN values with 0
    transactions.fillna(0, inplace=True)

    return transactions

    # DATASET GENERATION


Dataset_df = generate_transactions()

# EXTRACTING AND CONVERTING DATE-TIME DATA-TYPE TO NUMERICAL DATA -TYPE
import pandas as pd
import numpy as np


def extract_datetime_features(transactions):
    """
    Convert datetime columns in df to numeric features (year, month, day, weekday)
    and drop the original datetime columns.
    """
    transactions = transactions.copy()
    datetime_cols = transactions.select_dtypes(include=['datetime64[ns]']).columns
    for col in datetime_cols:
        # Ensure the column is datetime
        transactions[col] = pd.to_datetime(transactions[col], errors='coerce')

        # Extract numeric features
        transactions[f'{col}_year'] = transactions[col].dt.year
        transactions[f'{col}_month'] = transactions[col].dt.month
        transactions[f'{col}_day'] = transactions[col].dt.day
        transactions[f'{col}_weekday'] = transactions[col].dt.weekday
        transactions[f'{col}_dayofyear'] = transactions[col].dt.dayofyear
        transactions[f'{col}_is_weekend'] = transactions[col].dt.weekday.isin([5, 6]).astype(int)

        # Drop original datetime column
        transactions.drop(columns=[col], inplace=True)
    return transactions

    # SPLITTING DATASET INTO FEATURES AND TARGETS


from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from skopt import BayesSearchCV

# Train-Test Split (Chronological / Stratified) + Time-Based Train/Test Split

# Determine split index for chronological split (80% train, 20% test)
split_idx = int(len(Dataset_df) * 0.8)

# Features (X) and multi-targets (y)
X = Dataset_df.drop(columns=['approval_status', 'latency_ms', 'dynamic_cost'])
y_success = Dataset_df['approval_status']
y_latency = Dataset_df['latency_ms']
y_cost = Dataset_df['dynamic_cost']

# Train/Test split (chronological + multi-target)
X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

y_train_success = y_success.iloc[:split_idx]
y_test_success = y_success.iloc[split_idx:]

y_train_latency = y_latency.iloc[:split_idx]
y_test_latency = y_latency.iloc[split_idx:]

y_train_cost = y_cost.iloc[:split_idx]
y_test_cost = y_cost.iloc[split_idx:]

# Apply to all training datasets
X_train_success = extract_datetime_features(X_train)
X_train_latency = extract_datetime_features(X_train)
X_train_cost = extract_datetime_features(X_train)

# VERIFY THE SHAPE OF THE SPLITS
# Features
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# Targets
print("y_train_success shape:", y_train_success.shape)
print("y_test_success shape:", y_test_success.shape)

print("y_train_latency shape:", y_train_latency.shape)
print("y_test_latency shape:", y_test_latency.shape)

print("y_train_cost shape:", y_train_cost.shape)
print("y_test_cost shape:", y_test_cost.shape)

# BUILDING PIPELINES FOR TARGETS
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

# Identify categorical & numeric columns

categorical_cols = X.select_dtypes(include='object').columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ],
    remainder='passthrough'  # keep numeric features
)

# Pipeline for Settlement Success (Classification)

pipeline_success = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    ))
])

# Pipeline for Latency (Regression)

pipeline_latency = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(
        objective='reg:squarederror',
        random_state=42
    ))
])

# Pipeline for Dynamic Cost (Regression)

pipeline_cost = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(
        objective='reg:squarederror',
        random_state=42
    ))
])

# HYPERPARAMETER SEARCH SPACES AND TUNING PARAMETERS
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from xgboost import XGBClassifier, XGBRegressor
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

# Hyperparameter search spaces
search_space_clf = {
    'classifier__n_estimators': Integer(500, 1500),  # more trees → better learning
    'classifier__max_depth': Integer(3, 10),  # deeper trees may capture complex patterns
    'classifier__learning_rate': Real(0.005, 0.15, prior='log-uniform'),  # smaller step for stability
    'classifier__subsample': Real(0.6, 1.0),  # slightly more randomness
    'classifier__colsample_bytree': Real(0.5, 1.0),  # better feature diversity
    'classifier__colsample_bylevel': Real(0.5, 1.0),
    'classifier__gamma': Real(0.001, 0.01),  # allow stronger regularization
    'classifier__min_child_weight': Integer(1, 15),  # avoid splitting on very small nodes
    'classifier__reg_alpha': Real(0, 5),  # L1 regularisation
    'classifier__reg_lambda': Real(1, 10),  # L2 regularisation
    'classifier__scale_pos_weight': Real(0.0001, 0.1)
}

search_space_reg = {
    'regressor__n_estimators': Integer(300, 1500),  # more trees → more precise predictions
    'regressor__max_depth': Integer(3, 10),  # capture complex non-linear relationships
    'regressor__learning_rate': Real(0.005, 0.15, prior='log-uniform'),
    'regressor__subsample': Real(0.6, 1.0),  # randomness helps generalization
    'regressor__colsample_bytree': Real(0.5, 1.0),  # diverse features per tree
    'regressor__colsample_bylevel': Real(0.5, 1.0),
    'regressor__gamma': Real(0.001, 0.01),
    'regressor__min_child_weight': Integer(1, 15),
    'regressor__reg_alpha': Real(0, 5),
    'regressor__reg_lambda': Real(1, 10)
}

# Bayesian tuning setups

tscv = TimeSeriesSplit(n_splits=5)

bayes_success = BayesSearchCV(
    pipeline_success, search_space_clf, n_iter=80, cv=tscv, scoring='roc_auc', n_jobs=-1, verbose=2, random_state=42
)
bayes_latency = BayesSearchCV(
    pipeline_latency, search_space_reg, n_iter=80, cv=tscv, scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=2,
    random_state=42
)
bayes_cost = BayesSearchCV(
    pipeline_cost, search_space_reg, n_iter=80, cv=tscv, scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=2,
    random_state=42
)

# MODEL FITTING
bayes_success.fit(X_train_success, y_train_success)
bayes_latency.fit(X_train_latency, y_train_latency)
bayes_cost.fit(X_train_cost, y_train_cost)

# CONFIRMING SHAPE FOR PREDICTION
# GENERATE PREDICTIONS

# Transformation to datetime features in test sets before prediction
X_test_success = extract_datetime_features(X_test)
X_test_latency = extract_datetime_features(X_test)
X_test_cost = extract_datetime_features(X_test)

# Settlement Success probabilities
pred_success = bayes_success.predict_proba(X_test_success)[:, 1]  # probability of success

# Latency predictions (expected time in ms)
pred_latency = bayes_latency.predict(X_test_latency)

# Dynamic Cost predictions
pred_cost = bayes_cost.predict(X_test_cost)

# Check shapes to confirm alignment
print("Shapes:")
print("pred_success:", pred_success.shape)
print("pred_latency:", pred_latency.shape)
print("pred_cost:", pred_cost.shape)

# FITTED MODEL EVALUATION FUNCTION
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler


def evaluate_routes(success_model, latency_model, cost_model,
                    X_test_success, y_test_success,
                    X_test_latency, y_test_latency,
                    X_test_cost, y_test_cost,
                    candidate_routes_Dataset_df,
                    datetime_columns=None,
                    weights={'success': 0.4, 'latency': 0.3, 'cost': 0.3},
                    top_n=5):
    """
    Evaluate multiple candidate routes and select the best routes based on
    success probability, latency, and cost predictions.

    Parameters
    ----------
    success_model : trained classifier
    latency_model : trained regressor
    cost_model    : trained regressor
    X_test_success, y_test_success : test data for success model
    X_test_latency, y_test_latency : test data for latency model
    X_test_cost, y_test_cost       : test data for cost model
    candidate_routes_df : pd.DataFrame of routes to evaluate
    datetime_columns : list of datetime column names to convert into features
    weights : dict, weights for combined scoring
    top_n : int, number of top routes to return

    Returns
    -------
    best_route : pd.Series of the highest scored route
    metrics : dict of model evaluation metrics
    top_routes : pd.DataFrame of top N routes with predicted metrics & scores
    """

    # --- 1. Evaluate models on test sets ---
    metrics = {}

    # Success model metrics
    y_pred_prob = success_model.predict_proba(X_test_success)[:, 1]
    metrics['success'] = {
        'roc_auc': roc_auc_score(y_test_success, y_pred_prob),
        'log_loss': log_loss(y_test_success, y_pred_prob),
        'brier': brier_score_loss(y_test_success, y_pred_prob)
    }

    # Latency model metrics
    y_pred_latency = latency_model.predict(X_test_latency)
    metrics['latency'] = {
        'mae': mean_absolute_error(y_test_latency, y_pred_latency),
        'rmse': np.sqrt(mean_squared_error(y_test_latency, y_pred_latency)),
        'r2': r2_score(y_test_latency, y_pred_latency)
    }

    # Cost model metrics
    y_pred_cost = cost_model.predict(X_test_cost)
    metrics['cost'] = {
        'mae': mean_absolute_error(y_test_cost, y_pred_cost),
        'rmse': np.sqrt(mean_squared_error(y_test_cost, y_pred_cost)),
        'r2': r2_score(y_test_cost, y_pred_cost)
    }

    # --- 2. Prepare candidate routes ---
    routes_Dataset_df = candidate_routes_Dataset_df.copy()

    # Convert datetime columns to numeric features if specified
    if datetime_columns:
        for col in datetime_columns:
            routes_Dataset_df[col] = pd.to_datetime(routes_Dataset_df[col])
            routes_Dataset_df[f'{col}_year'] = routes_Dataset_df[col].dt.year
            routes_Dataset_df[f'{col}_month'] = routes_Dataset_df[col].dt.month
            routes_Dataset_df[f'{col}_day'] = routes_Dataset_df[col].dt.day
            routes_Dataset_df[f'{col}_weekday'] = routes_Dataset_df[col].dt.weekday
            routes_Dataset_df[f'{col}_dayofyear'] = routes_Dataset_df[col].dt.dayofyear
            routes_Dataset_df[f'{col}_is_weekend'] = routes_Dataset_df[col].dt.weekday >= 5

        # Drop original datetime columns
        routes_Dataset_df = routes_Dataset_df.drop(columns=datetime_columns)

    # --- 3. Predict metrics for candidate routes ---
    routes_Dataset_df['success_prob'] = success_model.predict_proba(routes_Dataset_df)[:, 1]
    routes_Dataset_df['pred_latency'] = latency_model.predict(routes_Dataset_df)
    routes_Dataset_df['pred_cost'] = cost_model.predict(routes_Dataset_df)

    # --- 4. Normalize latency and cost ---
    scaler = MinMaxScaler()
    routes_Dataset_df[['latency_scaled', 'cost_scaled']] = scaler.fit_transform(
        routes_Dataset_df[['pred_latency', 'pred_cost']]
    )

    # Invert so that lower latency/cost is better
    routes_Dataset_df['latency_score'] = 1 - routes_Dataset_df['latency_scaled']
    routes_Dataset_df['cost_score'] = 1 - routes_Dataset_df['cost_scaled']

    # --- 5. Compute combined score ---
    routes_Dataset_df['combined_score'] = (
            weights['success'] * routes_Dataset_df['success_prob'] +
            weights['latency'] * routes_Dataset_df['latency_score'] +
            weights['cost'] * routes_Dataset_df['cost_score']
    )

    # --- 6. Select best route ---
    best_route = routes_Dataset_df.loc[routes_Dataset_df['combined_score'].idxmax()]

    # --- 7. Return top N routes ---
    top_routes = routes_Dataset_df.sort_values('combined_score', ascending=False).head(top_n)

    return best_route, metrics, top_routes

    # MODEL EVALUATION RESULTS ON BEST ROUTE


# If you have a timestamp column
datetime_cols = ['timestamp']  # replace with your datetime column(s)

best_route, metrics, top_routes = evaluate_routes(
    bayes_success,
    bayes_latency,
    bayes_cost,
    X_test_success,
    y_test_success,
    X_test_latency,
    y_test_latency,
    X_test_cost,
    y_test_cost,
    candidate_routes_Dataset_df=Dataset_df.drop(columns=['approval_status', 'latency_ms', 'dynamic_cost']),
    datetime_columns=datetime_cols,
    weights={'success': 0.4, 'latency': 0.3, 'cost': 0.3},
    top_n=5
)

# Display
print("Model Metrics:")
print(metrics)

print("\nBest Route:")
print(best_route)

print("\nTop Routes:")
print(top_routes)


# SETTLEMENT & GRACEFUL DEGRADATION FUNCTIONS FOR THE MODEL

def choose_settlement_route(success_probs, pred_latency, pred_cost, congestion_scores=None):
    """
    Choose the best processor for settlement with graceful degradation.

    Parameters:
        success_probs (dict): predicted success probability for each processor
        pred_latency (dict): predicted latency for each processor
        pred_cost (dict): predicted cost for each processor
        congestion_scores (dict, optional): predicted congestion for each processor

    Returns:
        str: chosen processor
    """
    # Defaults for missing congestion scores
    if congestion_scores is None:
        congestion_scores = {p: 0.0 for p in success_probs.keys()}

    # Thresholds for settlement-conscious routing
    SUCCESS_THRESHOLD = 0.80
    MAX_LATENCY = 250
    MAX_CONGESTION = 0.85

    decisions = {}

    # Step 1: Apply settlement-conscious logic to each processor
    for p in success_probs.keys():
        if success_probs[p] < SUCCESS_THRESHOLD:
            decision = "reroute"
        elif pred_latency[p] > MAX_LATENCY:
            decision = "delay_or_reroute"
        elif congestion_scores[p] > MAX_CONGESTION:
            decision = "avoid_processor"
        else:
            decision = "execute"
        decisions[p] = decision

    # Step 2: Select processors eligible for execution
    eligible = [p for p, d in decisions.items() if d == "execute"]

    if eligible:
        # Choose the one with the highest success probability, then the lowest latency, then the lowest cost
        best = sorted(
            eligible,
            key=lambda p: (-success_probs[p], pred_latency[p], pred_cost[p])
        )[0]
    else:
        # Graceful degradation: pick the processor with the highest success probability anyway
        best = sorted(
            success_probs.keys(),
            key=lambda p: (-success_probs[p], pred_latency[p], pred_cost[p])
        )[0]

    return best

    # APPLICATION OF SETTLEMENT AND GRACEFUL DEGRADATION DECISIONS


test_probs = {"Processor A": 0.95, "Processor B": 0.80, "Processor C": 0.60}
test_latency = {"Processor A": 3.0, "Processor B": 1.5, "Processor C": 2.0}
test_cost = {"Processor A": 0.30, "Processor B": 0.20, "Processor C": 0.15}

chosen = choose_settlement_route(test_probs, test_latency, test_cost)
print(chosen)

if __name__ == "__main__":
    Dataset_df = generate_transactions()




