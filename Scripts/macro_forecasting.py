import pandas as pd
from fredapi import Fred
from prophet import Prophet
from pathlib import Path

# ==========================================
# CONFIG
# ==========================================

import os

FRED_API_KEY = os.getenv("FRED_API_KEY")

if not FRED_API_KEY:
    raise ValueError("FRED_API_KEY environment variable is missing.")

fred = Fred(api_key=FRED_API_KEY)

output_folder = Path("Output")
print("Current Working Directory:", Path.cwd())
print("Output Folder:", output_folder.resolve())
output_folder.mkdir(exist_ok=True)

# ==========================================
# DOWNLOAD DATA
# ==========================================

gdp = fred.get_series("GDP")
cpi = fred.get_series("CPIAUCSL")
unemployment = fred.get_series("UNRATE")
interest_rate = fred.get_series("FEDFUNDS")

# ==========================================
# CLEAN DATA
# ==========================================

macro_data = pd.concat(
    [gdp, cpi, unemployment, interest_rate],
    axis=1
)

macro_data.columns = [
    "GDP",
    "CPI",
    "Unemployment_Rate",
    "Interest_Rate"
]

macro_data = macro_data.dropna()

macro_data.to_csv(
    output_folder / "macroeconomic_data.csv"
)

# ==========================================
# CORRELATION MATRIX
# ==========================================

corr_matrix = macro_data.corr()

corr_matrix.to_csv(
    output_folder / "correlation_matrix.csv"
)

# ==========================================
# ECONOMIC HEALTH SCORE
# ==========================================

health_score = macro_data.copy()

health_score["GDP_Score"] = (
    (health_score["GDP"] - health_score["GDP"].min())
    /
    (health_score["GDP"].max() - health_score["GDP"].min())
)

health_score["CPI_Score"] = 1 - (
    (health_score["CPI"] - health_score["CPI"].min())
    /
    (health_score["CPI"].max() - health_score["CPI"].min())
)

health_score["Unemployment_Score"] = 1 - (
    (health_score["Unemployment_Rate"] - health_score["Unemployment_Rate"].min())
    /
    (health_score["Unemployment_Rate"].max() - health_score["Unemployment_Rate"].min())
)

health_score["Interest_Score"] = 1 - (
    (health_score["Interest_Rate"] - health_score["Interest_Rate"].min())
    /
    (health_score["Interest_Rate"].max() - health_score["Interest_Rate"].min())
)

health_score["Economic_Health_Score"] = (
    health_score["GDP_Score"] * 0.4 +
    health_score["CPI_Score"] * 0.2 +
    health_score["Unemployment_Score"] * 0.2 +
    health_score["Interest_Score"] * 0.2
) * 100

health_score.to_csv(
    output_folder / "economic_health_score.csv"
)

# ==========================================
# FORECAST CPI
# ==========================================

forecast_data = macro_data.reset_index()

forecast_data = forecast_data.rename(
    columns={
        forecast_data.columns[0]: "ds",
        "CPI": "y"
    }
)

forecast_data = forecast_data[["ds", "y"]]

model = Prophet()

model.fit(forecast_data)

future = model.make_future_dataframe(
    periods=12,
    freq="ME"
)

forecast = model.predict(future)

forecast[
    [
        "ds",
        "yhat",
        "yhat_lower",
        "yhat_upper"
    ]
].to_csv(
    output_folder / "cpi_forecast.csv",
    index=False
)

print("Done")