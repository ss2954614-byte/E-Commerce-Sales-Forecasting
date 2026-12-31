import pandas as pd

from app.custom_forecasting import (
    prepare_daily_revenue,
    create_features,
    chronological_split,
    train_models,
    train_final_model,
    recursive_forecast
)

# Load your dataset
df = pd.read_csv(r"C:\Users\ss295\Desktop\desktop\Data Science\Projects\E-Commerce Sales Forecasting\amazon_sales_dataset.csv")

# Prepare daily revenue
daily_revenue, summary = prepare_daily_revenue(
    df,
    "order_date",
    "total_revenue"
)

# Create features
X, y = create_features(daily_revenue)

# Split data chronologically
X_train, X_test, y_train, y_test = chronological_split(X, y)

# Compare models
models, model_results, predictions, best_model_name, best_model = train_models(
    X_train, y_train,
    X_test, y_test
)

print("\nModel Comparison:")
for model_name, metrics in model_results.items():
    print(f"\n{model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

print("\nSelected Model:", best_model_name)

final_model = train_final_model(
    best_model_name,
    X,
    y
)

print("\nFinal model trained successfully!")

# Retrain selected model on all historical data
final_model = train_final_model(
    best_model_name,
    X,
    y
)

# Generate forecasts
for horizon in [7, 30, 90]:

    forecast = recursive_forecast(
        final_model,
        daily_revenue,
        horizon
    )

    print(f"\n{horizon}-Day Forecast")
    print(forecast.head())

    print("Forecast days:", len(forecast))
    print("Start date:", forecast.index.min())
    print("End date:", forecast.index.max())
    print("Total forecast revenue:", round(forecast.sum(), 2))
    print("Average daily forecast:", round(forecast.mean(), 2))