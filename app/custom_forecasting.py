
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30"
]

def prepare_daily_revenue(df, date_column, revenue_column):
    """
    Clean transaction-level data and convert it
    into a continuous daily revenue time series.
    """

    # 1. Validate selected columns
    if date_column not in df.columns:
        raise ValueError("Selected date column does not exist.")

    if revenue_column not in df.columns:
        raise ValueError("Selected revenue column does not exist.")

    if date_column == revenue_column:
        raise ValueError("Date and revenue columns must differ.")

    # 2. Extract and convert columns
    dates = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    revenue = pd.to_numeric(
        df[revenue_column],
        errors="coerce"
    )

    # 3. Remove invalid and infinite values
    valid = (
        dates.notna()
        & revenue.notna()
        & np.isfinite(revenue)
    )

    clean_df = pd.DataFrame({
        "date": dates[valid].dt.normalize(),
        "revenue": revenue[valid]
    })

    if clean_df.empty:
        raise ValueError(
            "No valid date and revenue records found."
        )

    # 4. Aggregate transaction revenue by date
    daily = (
        clean_df.groupby("date")["revenue"]
        .sum()
        .sort_index()
    )

    # 5. Create a continuous daily date index
    full_dates = pd.date_range(
        start=daily.index.min(),
        end=daily.index.max(),
        freq="D"
    )

    missing_dates = len(full_dates) - len(daily)

    # 6. Fill missing calendar dates with zero revenue
    daily = daily.reindex(
        full_dates,
        fill_value=0
    )

    daily.index.name = "date"
    daily.name = "revenue"

    # 7. Return prepared time series and summary
    summary = {
        "original_rows": len(df),
        "valid_rows": int(valid.sum()),
        "removed_rows": int((~valid).sum()),
        "unique_transaction_dates": int(
            clean_df["date"].nunique()
        ),
        "missing_dates_filled": int(missing_dates),
        "total_days": len(daily),
        "total_revenue": float(daily.sum()),
        "average_daily_revenue": float(daily.mean()),
        "minimum_daily_revenue": float(daily.min()),
        "maximum_daily_revenue": float(daily.max())
    }

    return daily, summary



# ============================================================
# FEATURE ENGINEERING
# ============================================================

FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
]

MIN_HISTORY = 30


def create_features(daily_revenue):
    """
    Generate 12 time-series features for daily revenue forecasting.

    Parameters
    ----------
    daily_revenue : pandas Series
        Daily revenue with a DatetimeIndex.

    Returns
    -------
    X : pandas DataFrame
        Feature matrix containing 12 features.

    y : pandas Series
        Target revenue values.
    """

    if not isinstance(daily_revenue, pd.Series):
        raise TypeError("daily_revenue must be a pandas Series.")

    if not isinstance(daily_revenue.index, pd.DatetimeIndex):
        raise TypeError("Daily revenue must have a DatetimeIndex.")

    if len(daily_revenue) <= MIN_HISTORY:
        raise ValueError(
            f"At least {MIN_HISTORY + 1} daily observations are required."
        )

    if daily_revenue.isna().any():
        raise ValueError("Daily revenue contains missing values.")

    df = pd.DataFrame({
        "revenue": daily_revenue.astype(float)
    })

    dates = df.index

    # Calendar features
    df["day_of_week"] = dates.dayofweek
    df["day_of_month"] = dates.day
    df["month"] = dates.month
    df["quarter"] = dates.quarter
    df["year"] = dates.year
    df["is_weekend"] = (dates.dayofweek >= 5).astype(int)

    # Lag features
    df["lag_1"] = df["revenue"].shift(1)
    df["lag_7"] = df["revenue"].shift(7)
    df["lag_14"] = df["revenue"].shift(14)
    df["lag_30"] = df["revenue"].shift(30)

    # Rolling mean features
    previous_revenue = df["revenue"].shift(1)

    df["rolling_mean_7"] = (
        previous_revenue.rolling(window=7).mean()
    )

    df["rolling_mean_30"] = (
        previous_revenue.rolling(window=30).mean()
    )

    # Remove rows without sufficient historical information
    df = df.dropna()

    # Separate features and target
    X = df[FEATURE_COLUMNS]
    y = df["revenue"]

    return X, y



def chronological_split(X, y, test_size=0.20):
    """
    Split time-series features chronologically.
    No random shuffling is performed.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if len(X) != len(y):
        raise ValueError("X and y must have equal lengths.")

    split_index = int(len(X) * (1 - test_size))

    if split_index == 0 or split_index == len(X):
        raise ValueError("Insufficient observations for splitting.")

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test



def train_models(X_train, y_train, X_test, y_test):
    """
    Train Random Forest and Gradient Boosting models.
    Evaluate both models on chronological test data.
    """

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            random_state=42
        )
    }

    results = {}
    predictions = {}

    for name, model in models.items():

        # Train model
        model.fit(X_train, y_train)

        # Predict test observations
        y_pred = model.predict(X_test)

        # Evaluation metrics
        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        nonzero = np.asarray(y_test) != 0

        mape = (
            np.mean(
                np.abs(
                    (np.asarray(y_test)[nonzero] -
                     y_pred[nonzero]) /
                    np.asarray(y_test)[nonzero]
                )
            ) * 100
            if nonzero.any() else np.nan
        )

        total_actual = np.abs(np.asarray(y_test)).sum()

        wape = (
            np.abs(np.asarray(y_test) - y_pred).sum()
            / total_actual * 100
            if total_actual > 0 else np.nan
        )

        r2 = r2_score(y_test, y_pred)

        results[name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "MAPE": float(mape),
            "WAPE": float(wape),
            "R2": float(r2)
        }

        predictions[name] = y_pred

    # Select model with lowest test MAE
    best_model_name = min(
        results,
        key=lambda name: results[name]["MAE"]
    )

    best_model = models[best_model_name]

    return models, results, predictions, best_model_name, best_model




def evaluate_baselines(daily_revenue, y_train, y_test):
    """
    Evaluate simple forecasting baselines on the same
    chronological test period as the ML models.
    """

    start_date = y_test.index.min()

    baseline_predictions = {
        "Previous Day": daily_revenue.shift(1).reindex(y_test.index),

        "Same Weekday Last Week": (
            daily_revenue.shift(7).reindex(y_test.index)
        ),

        "Previous 30-Day Average": (
            daily_revenue.shift(1)
            .rolling(30)
            .mean()
            .reindex(y_test.index)
        ),

        "Training Period Average": pd.Series(
            float(y_train.mean()),
            index=y_test.index
        )
    }

    results = {}

    for name, predictions in baseline_predictions.items():

        valid = predictions.notna() & y_test.notna()

        actual = y_test[valid].to_numpy(dtype=float)
        predicted = predictions[valid].to_numpy(dtype=float)

        if len(actual) == 0:
            continue

        nonzero = actual != 0

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        mape = (
            np.mean(
                np.abs(
                    (actual[nonzero] - predicted[nonzero])
                    / actual[nonzero]
                )
            ) * 100
            if nonzero.any() else np.nan
        )

        wape = (
            np.abs(actual - predicted).sum()
            / np.abs(actual).sum() * 100
            if np.abs(actual).sum() > 0 else np.nan
        )

        r2 = r2_score(actual, predicted)

        results[name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "MAPE": float(mape),
            "WAPE": float(wape),
            "R2": float(r2)
        }

    return results




def train_final_model(best_model_name, X, y):

    if best_model_name == "Random Forest":
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )

    elif best_model_name == "Gradient Boosting":
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            random_state=42
        )

    else:
        raise ValueError("Unsupported model name.")

    # Train on the complete dataset
    model.fit(X, y)

    return model


def recursive_forecast(model, daily_revenue, horizon):

    if horizon not in (7, 30, 90):
        raise ValueError("Horizon must be 7, 30, or 90 days.")

    if not isinstance(daily_revenue.index, pd.DatetimeIndex):
        raise ValueError("daily_revenue must have a DatetimeIndex.")

    if len(daily_revenue) < 30:
        raise ValueError("At least 30 days of history are required.")

    history = list(daily_revenue.astype(float).values)

    last_date = pd.Timestamp(daily_revenue.index[-1])

    forecast_dates = []
    forecast_values = []

    for step in range(1, horizon + 1):

        future_date = last_date + pd.Timedelta(days=step)

        past = np.asarray(history, dtype=float)

        row = {
            "day_of_week": future_date.dayofweek,
            "day_of_month": future_date.day,
            "month": future_date.month,
            "quarter": future_date.quarter,
            "year": future_date.year,
            "is_weekend": int(future_date.dayofweek >= 5),

            "lag_1": past[-1],
            "lag_7": past[-7],
            "lag_14": past[-14],
            "lag_30": past[-30],

            "rolling_mean_7": past[-7:].mean(),
            "rolling_mean_30": past[-30:].mean()
        }

        X_next = pd.DataFrame(
            [row],
            columns=FEATURE_COLUMNS
        )

        prediction = float(model.predict(X_next)[0])

        # Revenue forecasts should not be negative
        prediction = max(prediction, 0.0)

        history.append(prediction)

        forecast_dates.append(future_date)
        forecast_values.append(prediction)

    forecast = pd.Series(
        forecast_values,
        index=pd.DatetimeIndex(forecast_dates, name="date"),
        name="forecast"
    )

    return forecast