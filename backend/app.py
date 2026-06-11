from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("../models/demand_model.pkl")

@app.get("/")
def home():
    return {"message": "AI Driver Demand API"}

@app.post("/predict")
def predict(
    zone_id: int,
    hour: int,
    dayofweek: int,
    month: int
):
    data = pd.DataFrame([{
        "zone_id": zone_id,
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month
    }])

    prediction = model.predict(data)[0]

    return {
        "predicted_demand": float(prediction)
    }