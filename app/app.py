"""
PERSON 4 - STEP 3: THE WEB APP
The app only READS files made by P4_step2_forecast.py (forecast.csv, history.csv, metrics.json, bands.json).
It never loads the model, so every click is instant and there is no scikit-learn version problem on the server.

Run on your computer:   python app.py          then open  http://127.0.0.1:5000
Run on Render:          gunicorn app:app
"""
import json
import os
import uuid

import numpy as np
import pandas as pd
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    send_file
)
from werkzeug.utils import secure_filename

from custom_forecasting import (
    prepare_daily_revenue,
    create_features,
    chronological_split,
    train_models,
    train_final_model,
    recursive_forecast,
    evaluate_baselines
)

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

# Custom Dataset Upload Configuration
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "local-development-key")


# Upload security configuration
MAX_UPLOAD_SIZE = 16 * 1024 * 1024  # 16 MB

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

ALLOWED_EXTENSIONS = {"csv"}
MAX_CSV_COLUMNS = 200


UPLOAD_FOLDER = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"csv"}

# Put the currency symbol here ONLY after Person 1 confirms what currency the dataset uses
# (for example "₹" or "$").  Leave it empty to show plain numbers.
CURRENCY = ""

HORIZONS = [7, 30, 90]
history = pd.read_csv(os.path.join(BASE, "data", "history.csv"), parse_dates=["date"])
forecast = pd.read_csv(os.path.join(BASE, "data", "forecast.csv"), parse_dates=["date"])
metrics = json.load(open(os.path.join(BASE, "data", "metrics.json")))
bands = json.load(open(os.path.join(BASE, "data", "bands.json")))


def money(value):
    return f"{CURRENCY}{value:,.0f}"


def allowed_file(filename):
    """
    Check whether the uploaded file has an allowed extension.
    """
    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_csv_file(file_path):
    """
    Validate CSV structure before processing the uploaded dataset.
    """

    if not os.path.isfile(file_path):
        raise ValueError("Uploaded file does not exist.")

    if os.path.getsize(file_path) == 0:
        raise ValueError("The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(
            file_path,
            nrows=10,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:
        raise ValueError(
            "Unsupported file encoding. Please save your dataset as UTF-8 CSV."
        )

    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file contains no readable data.")

    except pd.errors.ParserError:
        raise ValueError("The CSV file format is invalid.")

    if df.empty:
        raise ValueError("The CSV file has no data rows.")

    if len(df.columns) == 0:
        raise ValueError("The CSV file has no columns.")

    if len(df.columns) > MAX_CSV_COLUMNS:
        raise ValueError(
            f"Too many columns. Maximum allowed: {MAX_CSV_COLUMNS}."
        )

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names found. Please rename duplicate columns."
        )

    if any(str(column).strip() == "" for column in df.columns):
        raise ValueError(
            "The CSV contains empty column names."
        )

    return df




app.jinja_env.filters["money"] = money


def build_result(days):
    fc = forecast.head(days)
    total = float(fc["forecast"].sum())
    b = bands["total"][str(days)]
    avg = float(fc["forecast"].mean())
    recent_avg = float(history["revenue"].tail(30).mean())     # what the last 30 real days averaged

    # second chart: daily bars for a week, weekly totals for longer periods
    if days <= 7:
        bar_title = "Forecast for each day"
        labels = fc["date"].dt.strftime("%a %d %b").tolist()
        values = fc["forecast"].round(0).tolist()
    else:
        bar_title = "Forecast by week (7-day blocks)"
        chunks = [fc.iloc[i:i + 7] for i in range(0, len(fc), 7)]
        labels = [f"Week {i + 1}" + ("" if len(c) == 7 else f" ({len(c)} days)") for i, c in enumerate(chunks)]
        values = [round(float(c["forecast"].sum())) for c in chunks]

    hist = history.tail(90)
    return {
        "days": days,
        "total": total, "low": total * b["low"], "high": total * b["high"],
        "avg": avg, "day_low": avg * bands["day"]["low"], "day_high": avg * bands["day"]["high"],
        "recent_avg": recent_avg,
        "start": fc["date"].iloc[0].strftime("%d %b %Y"), "end": fc["date"].iloc[-1].strftime("%d %b %Y"),
        "chart": {
            "hist_x": hist["date"].dt.strftime("%Y-%m-%d").tolist(), "hist_y": hist["revenue"].tolist(),
            "fc_x": fc["date"].dt.strftime("%Y-%m-%d").tolist(), "fc_y": fc["forecast"].tolist(),
            "lo_y": fc["lower"].tolist(), "hi_y": fc["upper"].tolist(),
            "bar_title": bar_title, "bar_x": labels, "bar_y": values,
        },
    }


@app.route("/")
def index():
    days_raw = request.args.get("days")
    result, error = None, None
    selected = 30
    if days_raw is not None:                           # the form was submitted
        try:
            days = int(days_raw)
        except ValueError:
            days = None
        if days not in HORIZONS:
            error = "Pick a forecast period of 7, 30 or 90 days."
        else:
            selected = days
            result = build_result(days)
    return render_template("index.html", horizons=HORIZONS, selected_days=selected, result=result,
                           error=error, metrics=metrics, last_date=history["date"].max().strftime("%d %b %Y"))





def suggest_column(columns, keywords):
    """Suggest a column based on common column names."""
    for column in columns:
        normalized = str(column).lower().strip().replace(" ", "_")

        if any(keyword in normalized for keyword in keywords):
            return column

    return ""


def get_dataset_suggestions(columns):
    date_column = suggest_column(
        columns,
        ("date", "timestamp")
    )

    revenue_column = suggest_column(
        columns,
        ("revenue", "sales", "amount")
    )

    return date_column, revenue_column

@app.route("/custom-upload", methods=["GET", "POST"])

def custom_upload():
    error = None
    preview = None
    columns = []
    filename = None

    suggested_date = ""
    suggested_revenue = ""

    if request.method == "POST":
        uploaded_file = request.files.get("dataset")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select a CSV file."

        elif not allowed_file(uploaded_file.filename):
            error = "Only CSV files are supported."

        else:
            safe_name = secure_filename(uploaded_file.filename)

            if not safe_name:
                error = "Invalid filename."

            else:
                unique_name = f"{uuid.uuid4().hex}_{safe_name}"
                file_path = os.path.join(UPLOAD_FOLDER, unique_name)

                uploaded_file.save(file_path)

                try:
                    preview_df = validate_csv_file(file_path)

                    if preview_df.empty or len(preview_df.columns) == 0:
                        raise ValueError("The CSV file is empty.")

                    columns = preview_df.columns.tolist()
                    suggested_date, suggested_revenue = get_dataset_suggestions(columns)
                    preview = (
                        preview_df.fillna("")
                        .astype(str)
                        .to_dict(orient="records")
                    )

                    filename = safe_name
                    session["custom_dataset_filename"] = unique_name

                except (
                    pd.errors.ParserError,
                    pd.errors.EmptyDataError,
                    UnicodeDecodeError,
                    ValueError,
                    OSError
                ) as e:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                
                    error = f"Unable to read CSV file: {e}"

    return render_template(
        "custom_upload.html",
        error=error,
        preview=preview,
        columns=columns,
        filename=filename,
        suggested_date=suggested_date,
        suggested_revenue=suggested_revenue,
        validation_summary=None
    )



@app.route("/custom-configure", methods=["POST"])
def custom_configure():

    unique_name = session.get("custom_dataset_filename")

    if not unique_name:
        return "Please upload a CSV dataset first.", 400

    # Prevent path manipulation
    unique_name = os.path.basename(unique_name)

    if not allowed_file(unique_name):
        return "Invalid uploaded file.", 400

    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    if not os.path.isfile(file_path):
        return "Uploaded dataset not found. Please upload it again.", 404

    date_column = request.form.get("date_column")
    revenue_column = request.form.get("revenue_column")

    try:
        # Read uploaded dataset
        df = pd.read_csv(file_path, encoding="utf-8-sig")

        if df.empty:
            raise ValueError("Dataset contains no records.")

        # Validate selected columns
        if not date_column or date_column not in df.columns:
            raise ValueError("Invalid date column selected.")

        if not revenue_column or revenue_column not in df.columns:
            raise ValueError("Invalid revenue column selected.")

        if date_column == revenue_column:
            raise ValueError(
                "Date and revenue columns must be different."
            )

        # Convert date and revenue values
        dates = pd.to_datetime(
            df[date_column],
            errors="coerce"
        )

        revenue = pd.to_numeric(
            df[revenue_column],
            errors="coerce"
        )

        # Remove invalid and infinite values from validation
        valid_rows = (
            dates.notna()
            & revenue.notna()
            & np.isfinite(revenue)
        )

        usable_rows = int(valid_rows.sum())

        unique_days = int(
            dates[valid_rows].dt.normalize().nunique()
        )

        # Require sufficient historical data
        if unique_days < 31:
            raise ValueError(
                f"Only {unique_days} valid dates found. "
                "At least 31 distinct calendar dates are required."
            )

        # Prepare daily revenue
        daily_revenue, preprocessing_summary = prepare_daily_revenue(
            df,
            date_column,
            revenue_column
        )

        if daily_revenue.empty or len(daily_revenue) < 31:
            raise ValueError(
                "Insufficient valid daily revenue data."
            )

        if not np.isfinite(daily_revenue.to_numpy()).all():
            raise ValueError(
                "Processed revenue contains invalid numeric values."
            )

        # Save processed daily revenue
        processed_filename = f"processed_{uuid.uuid4().hex}.csv"

        processed_path = os.path.join(
            UPLOAD_FOLDER,
            processed_filename
        )

        daily_revenue.rename_axis("date").reset_index().to_csv(
            processed_path,
            index=False
        )

        # Save validated dataset information in session
        session["custom_date_column"] = date_column
        session["custom_revenue_column"] = revenue_column
        session["custom_processed_filename"] = processed_filename

        validation_summary = {
            "total_rows": len(df),
            "usable_rows": usable_rows,
            "invalid_rows": len(df) - usable_rows,
            "unique_days": unique_days,
            "date_column": date_column,
            "revenue_column": revenue_column
        }

        # Prepare original dataset preview
        preview_df = (
            df.head(10)
            .fillna("")
            .astype(str)
        )

        preview = preview_df.to_dict(orient="records")

        # Prepare daily revenue preview
        daily_preview_df = (
            daily_revenue.head(10)
            .rename_axis("date")
            .reset_index()
        )

        daily_preview_df["date"] = (
            daily_preview_df["date"].dt.strftime("%Y-%m-%d")
        )

        daily_preview = daily_preview_df.to_dict(
            orient="records"
        )

        return render_template(
            "custom_upload.html",
            error=None,
            preview=preview,
            columns=df.columns.tolist(),
            filename=os.path.basename(unique_name).split("_", 1)[-1],
            suggested_date=date_column,
            suggested_revenue=revenue_column,
            validation_summary=validation_summary,
            preprocessing_summary=preprocessing_summary,
            daily_preview=daily_preview
        )

    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError
    ) as e:

        app.logger.warning(
            "Dataset configuration failed: %s", str(e)
        )

        return render_template(
            "custom_upload.html",
            error=str(e),
            preview=None,
            columns=[],
            filename=None,
            suggested_date="",
            suggested_revenue="",
            validation_summary=None,
            preprocessing_summary=None,
            daily_preview=None
        ), 400





@app.route("/custom-forecast", methods=["POST"])
def custom_forecast():

    # 1. Get processed dataset from session
    processed_filename = session.get("custom_processed_filename")
    
    if not processed_filename:
        return "Please validate your dataset first.", 400
    
    processed_filename = os.path.basename(processed_filename)
    
    if not processed_filename.startswith("processed_"):
        return "Invalid processed dataset reference.", 400
    
    if not allowed_file(processed_filename):
        return "Invalid processed dataset file.", 400
    
    processed_path = os.path.join(
        UPLOAD_FOLDER,
        processed_filename
    )
    
    if not os.path.isfile(processed_path):
        return "Processed dataset not found. Please upload again.", 404

    # 2. Validate forecast horizon
    try:
        horizon = int(request.form.get("horizon", 30))
    except (TypeError, ValueError):
        return "Invalid forecast period.", 400

    if horizon not in HORIZONS:
        return "Choose 7, 30, or 90 days.", 400

    try:
        # 3. Load processed daily revenue
        processed_df = pd.read_csv(
            processed_path,
            parse_dates=["date"]
        )
        
        if processed_df.empty:
            raise ValueError("Processed dataset is empty.")
        
        if not {"date", "revenue"}.issubset(processed_df.columns):
            raise ValueError("Processed dataset has an invalid structure.")
        
        if processed_df["date"].isna().any():
            raise ValueError("Processed dataset contains invalid dates.")
        
        if not np.isfinite(
            pd.to_numeric(
                processed_df["revenue"],
                errors="coerce"
            ).to_numpy(dtype=float)
        ).all():
            raise ValueError("Processed dataset contains invalid revenue values.")
        
        daily_revenue = (
            processed_df
            .set_index("date")["revenue"]
            .sort_index()
        )

        # 4. Generate features
        X, y = create_features(daily_revenue)

        # 5. Chronological train-test split
        X_train, X_test, y_train, y_test = chronological_split(
            X, y
        )

        # 6. Train and compare ML models
        (
            models,
            model_results,
            predictions,
            best_model_name,
            best_model
        ) = train_models(
            X_train,
            y_train,
            X_test,
            y_test
        )

        # 7. Evaluate baseline models
        baseline_results = evaluate_baselines(
            daily_revenue,
            y_train,
            y_test
        )

        # 8. Retrain selected model on all historical data
        final_model = train_final_model(
            best_model_name,
            X,
            y
        )

        # 9. Generate future forecast
        forecast = recursive_forecast(
            final_model,
            daily_revenue,
            horizon
        )

                
        # Save forecast results as a downloadable CSV
        
        export_filename = f"forecast_{uuid.uuid4().hex}.csv"
        
        export_path = os.path.join(
            UPLOAD_FOLDER,
            export_filename
        )
        
        export_df = pd.DataFrame({
            "date": forecast.index.strftime("%Y-%m-%d"),
            "predicted_revenue": forecast.values
        })
        
        export_df.to_csv(
            export_path,
            index=False
        )
        
        # Store the export filename in the session
        session["custom_forecast_filename"] = export_filename
        

        # 10. Prepare forecast table
        forecast_table = [
            {
                "date": date.strftime("%d %b %Y"),
                "revenue": float(value)
            }
            for date, value in forecast.items()
        ]

        # 11. Prepare model comparison
        model_comparison = []

        for name, metric_values in model_results.items():
            model_comparison.append({
                "name": name,
                **metric_values
            })

        baseline_comparison = []

        for name, metric_values in baseline_results.items():
            baseline_comparison.append({
                "name": name,
                **metric_values
            })

        # 12. Calculate forecast summary
        total_forecast = float(forecast.sum())
        average_forecast = float(forecast.mean())

        recent_average = float(
            daily_revenue.tail(30).mean()
        )

        # 13. Prepare chart data
        recent_history = daily_revenue.tail(90)

        chart_data = {
            "history_dates": [
                date.strftime("%Y-%m-%d")
                for date in recent_history.index
            ],
            "history_values": [
                float(value)
                for value in recent_history.values
            ],
            "forecast_dates": [
                date.strftime("%Y-%m-%d")
                for date in forecast.index
            ],
            "forecast_values": [
                float(value)
                for value in forecast.values
            ]
        }

        # 14. Display results
        return render_template(
            "custom_results.html",
            horizon=horizon,
            best_model_name=best_model_name,
            model_comparison=model_comparison,
            baseline_comparison=baseline_comparison,
            forecast_table=forecast_table,
            total_forecast=total_forecast,
            average_forecast=average_forecast,
            recent_average=recent_average,
            last_history_date=daily_revenue.index.max().strftime(
                "%d %b %Y"
            ),
            forecast_start=forecast.index.min().strftime(
                "%d %b %Y"
            ),
            forecast_end=forecast.index.max().strftime(
                "%d %b %Y"
            ),
            chart_data=chart_data
        )

    except ValueError as e:

        app.logger.warning(
            "Forecast validation failed: %s", str(e)
        )

        return f"Unable to generate forecast: {e}", 400

    except Exception:

        app.logger.exception(
            "Unexpected error during custom forecasting."
        )

        return (
            "An unexpected error occurred while generating "
            "your forecast. Please check your dataset and try again."
        ), 500




@app.route("/download-custom-forecast")
def download_custom_forecast():

    # Get export filename from session
    export_filename = session.get(
        "custom_forecast_filename"
    )

    if not export_filename:
        return "No forecast file available. Generate a forecast first.", 404

    # Prevent path traversal
    export_filename = os.path.basename(export_filename)

    if not export_filename.startswith("forecast_"):
        return "Invalid forecast file reference.", 400

    if not allowed_file(export_filename):
        return "Invalid file type.", 400

    export_path = os.path.join(
        UPLOAD_FOLDER,
        export_filename
    )

    if not os.path.isfile(export_path):
        return "Forecast file not found. Please generate it again.", 404

    return send_file(
        export_path,
        as_attachment=True,
        download_name="custom_revenue_forecast.csv",
        mimetype="text/csv"
    )





@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "custom_upload.html",
        error="File is too large. Maximum upload size is 16 MB.",
        preview=None,
        columns=[],
        filename=None,
        suggested_date="",
        suggested_revenue="",
        validation_summary=None,
        preprocessing_summary=None,
        daily_preview=None
    ), 413





if __name__ == "__main__":
    app.run(debug=True)
