from fastapi import FastAPI
from pydantic import BaseModel
from prophet import Prophet
import pandas as pd

app = FastAPI()

class ForecastRequest(BaseModel):
    data: list
    periods: int = 3

@app.get("/")
def root():
    return {"message": "Forecast service running"}

@app.post("/forecast/monthly-demand")
def forecast_monthly_demand(payload: ForecastRequest):
    df = pd.DataFrame(payload.data)

    if len(df) < 6:
        return {
            "success": False,
            "message": "At least 6 monthly records are required.",
            "data": []
        }

    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"])

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    model.fit(df)

    future = model.make_future_dataframe(
        periods=payload.periods,
        freq="MS"
    )

    forecast = model.predict(future)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(
        payload.periods
    )

    return {
        "success": True,
        "data": [
            {
                "month": row["ds"].strftime("%Y-%m"),
                "forecastRequests": max(0, round(row["yhat"])),
                "lowerBound": max(0, round(row["yhat_lower"])),
                "upperBound": max(0, round(row["yhat_upper"]))
            }
            for _, row in result.iterrows()
        ]
    }