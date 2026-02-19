from fastapi import FastAPI
import pandas as pd
import joblib
from services.risk_engine import compute_national_risk

app = FastAPI(title="Bharat Health Sentinel API")

df = pd.read_csv("data/synthetic_dataset.csv")
model = joblib.load("data/pretrained_model.pkl")

@app.get("/national-summary")
def national_summary():
    latest = df.groupby("state").tail(1)
    X = latest[["rainfall","contamination","cases"]]
    predictions = model.predict(X)
    risk_levels = [compute_national_risk(p) for p in predictions]

    return {
        "states": latest["state"].tolist(),
        "risk_levels": risk_levels,
        "cases": latest["cases"].tolist()
    }
