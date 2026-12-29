from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "bike_model.joblib"

app = FastAPI(
    title="Bike Rental Demand Prediction API",
    description="Predicts hourly bike rental demand from weather and calendar inputs.",
    version="1.0.0"
)

model = None

@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError("Model file not found. Run python train_model.py first.")
    model = joblib.load(MODEL_PATH)

class BikeFeatures(BaseModel):
    Year: int = Field(ge=2017, le=2035)
    Month: int = Field(ge=1, le=12)
    DayOfWeek: int = Field(ge=0, le=6, description="0=Monday, 6=Sunday")
    Hour: int = Field(ge=0, le=23)
    Temperature: float = Field(alias="Temperature(°C)", ge=-30, le=50)
    Humidity: int = Field(alias="Humidity(%)", ge=0, le=100)
    WindSpeed: float = Field(alias="Wind speed (m/s)", ge=0, le=50)
    Visibility: int = Field(alias="Visibility (10m)", ge=0, le=2000)
    DewPoint: float = Field(alias="Dew point temperature(°C)", ge=-50, le=40)
    SolarRadiation: float = Field(alias="Solar Radiation (MJ/m2)", ge=0, le=10)
    Rainfall: float = Field(alias="Rainfall(mm)", ge=0, le=1000)
    Snowfall: float = Field(alias="Snowfall (cm)", ge=0, le=100)
    Seasons: Literal["Winter", "Spring", "Summer", "Autumn"]
    Holiday: Literal["Holiday", "No Holiday"]
    FunctioningDay: Literal["Yes", "No"] = Field(alias="Functioning Day")

    model_config = {"populate_by_name": True}

@app.get("/")
def home():
    return {"message": "Bike Rental Prediction API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(features: BikeFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        row = pd.DataFrame([{
            "Year": features.Year,
            "Month": features.Month,
            "DayOfWeek": features.DayOfWeek,
            "Hour": features.Hour,
            "Temperature(°C)": features.Temperature,
            "Humidity(%)": features.Humidity,
            "Wind speed (m/s)": features.WindSpeed,
            "Visibility (10m)": features.Visibility,
            "Dew point temperature(°C)": features.DewPoint,
            "Solar Radiation (MJ/m2)": features.SolarRadiation,
            "Rainfall(mm)": features.Rainfall,
            "Snowfall (cm)": features.Snowfall,
            "Seasons": features.Seasons,
            "Holiday": features.Holiday,
            "Functioning Day": features.FunctioningDay
        }])
        prediction = max(0, round(float(model.predict(row)[0])))
        return {
            "predicted_bike_count": prediction,
            "message": "Prediction successful",
            "note": "This is a model estimate, not a guaranteed rental count."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed. Check API logs.") from exc
