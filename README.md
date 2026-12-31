# E-Commerce Sales Forecasting

An end-to-end Machine Learning application that forecasts future e-commerce revenue using historical sales data. The platform provides an existing demo dashboard as well as the ability to upload custom CSV datasets, automatically preprocess sales data, train forecasting models, compare performance, and generate future revenue predictions.

**Live Application:** [E-Commerce Sales Forecasting](https://e-commerce-sales-forecasting-wt3p.onrender.com)

**GitHub Repository:** [E-Commerce Sales Forecasting](https://github.com/ss2954614-byte/E-Commerce-Sales-Forecasting)

---

## Project Overview

The objective of this project is to develop a dynamic revenue forecasting platform that helps users understand historical sales patterns and predict future revenue.

The application supports two modes:

1. **Demo Forecasting:** Explore the existing e-commerce sales forecasting dashboard with preconfigured data and forecasts.
2. **Custom Dataset Forecasting:** Upload your own CSV dataset, select date and revenue columns, preprocess the data, train machine learning models, evaluate performance, and generate forecasts.

## Key Features

- **Interactive Dashboard:** Visualize historical sales and predicted revenue.
- **Dynamic CSV Upload:** Upload custom e-commerce transaction datasets.
- **Automatic Data Preprocessing:** Handle date conversion, invalid values, missing calendar dates, and daily revenue aggregation.
- **Feature Engineering:** Generate calendar-based, lag-based, and rolling-average features.
- **Machine Learning Models:** Train and compare Random Forest and Gradient Boosting.
- **Model Evaluation:** Evaluate models using MAE, RMSE, MAPE, WAPE, and R².
- **Baseline Comparison:** Compare ML models against simple forecasting approaches.
- **Multiple Forecast Horizons:** Generate 7-day, 30-day, and 90-day forecasts.
- **Interactive Visualizations:** Explore historical and forecasted revenue.
- **CSV Export:** Download generated forecast results.
- **Web Deployment:** Access the application through a live Render deployment.

## Technology Stack

| Category             | Technologies                     |
| -------------------- | -------------------------------- |
| Programming Language | Python                           |
| Data Processing      | Pandas, NumPy                    |
| Data Visualization   | Matplotlib, Seaborn, Plotly      |
| Machine Learning     | Scikit-learn                     |
| Models               | Random Forest, Gradient Boosting |
| Web Framework        | Flask                            |
| Frontend             | HTML, CSS, JavaScript            |
| Deployment           | Render                           |
| Version Control      | Git, GitHub                      |
| Production Server    | Gunicorn                         |

## Machine Learning Workflow

The custom forecasting pipeline follows these steps:

1. **Dataset Upload:** The user uploads a CSV file.
2. **Column Selection:** The user selects the date and revenue columns.
3. **Data Validation:** Validate the uploaded dataset and selected columns.
4. **Data Preprocessing:** Convert dates, clean invalid records, and aggregate transaction revenue into daily revenue.
5. **Feature Engineering:** Generate features from historical revenue.
6. **Train-Test Split:** Split the data chronologically to preserve time order.
7. **Model Training:** Train Random Forest and Gradient Boosting models.
8. **Model Evaluation:** Compare model performance using multiple regression metrics.
9. **Final Model Training:** Retrain the selected model using all available feature data.
10. **Revenue Forecasting:** Generate future predictions recursively.
11. **Visualization and Export:** Display forecast results and allow CSV downloads.

## Feature Engineering

The forecasting model uses 12 features:

| Feature         | Description                     |
| --------------- | ------------------------------- |
| day_of_week     | Day of the week                 |
| day_of_month    | Day of the month                |
| month           | Month number                    |
| quarter         | Calendar quarter                |
| year            | Calendar year                   |
| is_weekend      | Weekend indicator               |
| lag_1           | Previous day's revenue          |
| lag_7           | Revenue from 7 days earlier     |
| lag_14          | Revenue from 14 days earlier    |
| lag_30          | Revenue from 30 days earlier    |
| rolling_mean_7  | Previous 7-day average revenue  |
| rolling_mean_30 | Previous 30-day average revenue |

A minimum history of 30 days is required for feature generation.

## Model Performance

The following results were obtained using the project's Amazon sales dataset.

### Machine Learning Model Comparison

| Evaluation Metric | Random Forest | Gradient Boosting |
| ----------------- | ------------: | ----------------: |
| MAE               |      5,788.38 |          5,799.69 |
| RMSE              |      7,292.56 |          7,255.80 |
| MAPE              |        13.45% |            13.42% |
| WAPE              |        12.98% |            13.01% |
| R²                |       -0.0081 |            0.0020 |

**Selected Model: Random Forest**

Random Forest was selected based on its slightly lower Mean Absolute Error (MAE). Gradient Boosting performed slightly better in RMSE, MAPE, and R².

### Baseline Comparison

The models were also evaluated against simple forecasting baselines:

- Previous Day Revenue
- Same Weekday Last Week
- Previous 30-Day Average
- Training Period Average

This comparison helps evaluate whether machine learning provides an improvement over straightforward historical forecasting methods.

**Note:** The model results are dataset-specific. The slightly negative Random Forest R² indicates that its performance on this test set was not better than predicting the test-set mean under the R² criterion. Results should therefore be interpreted alongside baseline metrics and other evaluation measures.

## Forecasting Horizons

The application supports three forecasting periods:

| Forecast Horizon | Purpose                      |
| ---------------- | ---------------------------- |
| 7 Days           | Short-term revenue planning  |
| 30 Days          | Monthly revenue planning     |
| 90 Days          | Long-term revenue estimation |

The forecasting process uses recursive prediction, where each predicted day's revenue becomes part of the historical input for subsequent predictions.

## Project Structure

```text
E-Commerce-Sales-Forecasting/
│
├── app/
│   ├── app.py
│   ├── custom_forecasting.py
│   ├── forecast_utils.py
│   │
│   ├── data/
│   │   ├── history.csv
│   │   ├── forecast.csv
│   │   ├── metrics.json
│   │   └── bands.json
│   │
│   ├── models/
│   │
│   ├── uploads/
│   │   └── .gitkeep
│   │
│   ├── static/
│   │   └── style.css
│   │
│   └── templates/
│       ├── index.html
│       ├── custom_upload.html
│       └── custom_results.html
│
├── test_custom_forecasting.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ss2954614-byte/E-Commerce-Sales-Forecasting.git
```

### 2. Navigate to the Project Directory

```bash
cd E-Commerce-Sales-Forecasting
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Flask Secret Key

**Windows PowerShell:**

```powershell
$env:FLASK_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
```

For persistent configuration, set your own environment variable through your system or deployment platform.

### 6. Run the Application

From the project root:

```bash
python app/app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000/
```

## How to Use the Application

### Demo Forecasting

1. Open the application homepage.
2. Explore the original forecasting dashboard.
3. Select the required forecasting horizon.
4. View historical revenue and forecast results.

### Custom Dataset Forecasting

1. Open the homepage.
2. Click **Upload Your Own Dataset**.
3. Upload a CSV file containing historical sales transactions.
4. Select the appropriate date and revenue columns.
5. Review the dataset validation and preprocessing summary.
6. Select the forecast horizon.
7. Start the forecasting process.
8. Review model comparison and evaluation metrics.
9. Explore the interactive revenue forecast chart.
10. Download the forecast as a CSV file.

### Expected Dataset Format

A custom dataset should contain:

- A date column containing valid transaction dates.
- A revenue column containing numeric transaction revenue.
- At least 31 distinct valid dates to generate the required forecasting features.

Example:

| order_date | total_revenue |
| ---------- | ------------: |
| 2023-01-01 |          2500 |
| 2023-01-02 |          3200 |
| 2023-01-03 |          4100 |
| 2023-01-04 |          2800 |

The actual column names can differ because users select the relevant columns during upload.

## Testing

The project includes a test script for the custom forecasting pipeline.

Run:

```bash
python test_custom_forecasting.py
```

The test script covers:

- Daily revenue preparation
- Feature engineering
- Chronological train-test splitting
- Model training and comparison
- Final model training
- Recursive 7-day, 30-day, and 90-day forecasts

## Deployment

The application is deployed on **Render**.

**Live URL:** [https://e-commerce-sales-forecasting-wt3p.onrender.com](https://e-commerce-sales-forecasting-wt3p.onrender.com)

Deployment configuration:

| Setting       | Value                             |
| ------------- | --------------------------------- |
| Platform      | Render                            |
| Runtime       | Python 3                          |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn --chdir app app:app`    |
| Branch        | `feature/custom-dataset-upload`   |

The Flask application uses the `FLASK_SECRET_KEY` environment variable for session security.

## Future Improvements

- Implement advanced time-series forecasting models such as ARIMA, SARIMA, and Prophet.
- Add XGBoost and LightGBM model comparisons.
- Improve forecasting accuracy through hyperparameter optimization.
- Add product-wise and category-wise revenue forecasting.
- Introduce seasonal trend and anomaly detection.
- Add user authentication and saved forecasting history.
- Integrate persistent storage for uploaded datasets and generated forecasts.
- Improve model explainability using SHAP.
- Add automated model retraining and monitoring.

## Limitations

- Forecast quality depends on the amount and quality of historical data.
- The current feature engineering approach requires at least 30 days of history.
- Recursive forecasting can accumulate prediction errors over longer horizons.
- Missing calendar dates are filled with zero revenue, which assumes no recorded transactions on those dates.
- Free Render hosting uses ephemeral storage, so uploaded datasets and generated files are not guaranteed to persist after restarts or redeployments.

## Author

**Suhail**

- GitHub: [ss2954614-byte](https://github.com/ss2954614-byte/)
- LinkedIn: [suhailai](https://www.linkedin.com/in/suhailai)
- Portfolio: [Suhail AI Portfolio](https://suhailai.lovable.app/)

---

**If you find this project useful, consider giving the repository a star!**
