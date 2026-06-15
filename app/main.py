from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model.pkl"

app = FastAPI(
    title="Churn Prediction API",
    description="A FastAPI service that returns churn probability, predicted class, and risk illustration.",
    version="1.0.0",
)

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                "Saved model not found. Run `python train_model.py` before starting the API."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class CustomerChurnRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    tenure: int = Field(..., ge=0, le=72)
    monthly_charges: float = Field(..., ge=0)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "None"]
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer",
        "Credit card",
    ]
    senior_citizen: bool
    partner: bool
    dependents: bool


class BatchChurnRequest(BaseModel):
    customers: List[CustomerChurnRequest]


class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_class: str
    risk_illustration: str


def format_risk(probability: float) -> str:
    if probability >= 0.75:
        return (
            "High churn risk: the customer is likely to leave soon. "
            "Consider retention incentives and additional outreach."
        )
    if probability >= 0.5:
        return (
            "Moderate churn risk: the customer has signs of attrition. "
            "Review service usage and customer satisfaction measures."
        )
    return (
        "Low churn risk: the customer is currently stable. "
        "Maintain engagement and continue regular service checks."
    )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: CustomerChurnRequest):
    model = get_model()
    input_df = pd.DataFrame([request.model_dump()])
    try:
        probability = model.predict_proba(input_df)[0][1]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    prediction = "churn" if probability >= 0.5 else "no_churn"
    return PredictionResponse(
        churn_probability=round(float(probability), 4),
        predicted_class=prediction,
        risk_illustration=format_risk(probability),
    )


@app.post("/batch_predict")
async def batch_predict(request: BatchChurnRequest):
    model = get_model()
    input_df = pd.DataFrame([customer.model_dump() for customer in request.customers])
    if input_df.empty:
        raise HTTPException(status_code=400, detail="At least one customer is required.")

    try:
        probabilities = model.predict_proba(input_df)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "predictions": [
            {
                "churn_probability": round(float(probability), 4),
                "predicted_class": "churn" if probability >= 0.5 else "no_churn",
                "risk_illustration": format_risk(probability),
            }
            for probability in probabilities
        ]
    }
