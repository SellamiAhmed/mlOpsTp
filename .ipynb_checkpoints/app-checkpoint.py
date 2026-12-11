import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


class ChurnInput(BaseModel):
    CreditScore: int = Field(..., ge=300, le=900, description="Customer credit score")
    Gender: str = Field(..., description="Gender ('Male' or 'Female')")
    Age: int = Field(..., ge=18, le=120, description="Customer age in years")
    Tenure: int = Field(..., ge=0, le=50, description="Number of years with the bank")
    Balance: float = Field(..., ge=0.0, description="Account balance")
    NumOfProducts: int = Field(..., ge=1, le=10, description="Number of bank products")
    HasCrCard: int = Field(..., ge=0, le=1, description="Has credit card (0 or 1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Is active member (0 or 1)")
    EstimatedSalary: float = Field(..., ge=0.0, description="Estimated salary")


app = FastAPI(title="Churn Prediction API", version="0.1.0")

try:
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to load model or scaler: {exc}") from exc


def _encode_gender(gender: str) -> int:
    normalized = gender.strip().lower()
    if normalized in {"male", "m", "1"}:
        return 1
    if normalized in {"female", "f", "0"}:
        return 0
    raise ValueError(f"Invalid Gender value '{gender}'. Expected 'Male' or 'Female'.")


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.post("/predict")
def predict_churn(payload: ChurnInput) -> dict:
    try:
        raw = payload.model_dump()
        row = {
            "CreditScore": raw["CreditScore"],
            "Gender": _encode_gender(raw["Gender"]),
            "Age": raw["Age"],
            "Tenure": raw["Tenure"],
            "Balance": raw["Balance"],
            "NumOfProducts": raw["NumOfProducts"],
            "HasCrCard": raw["HasCrCard"],
            "IsActiveMember": raw["IsActiveMember"],
            "EstimatedSalary": raw["EstimatedSalary"],
        }
        df = pd.DataFrame([[row[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        raw_prediction = predict(df, model=model, model_path=MODEL_PATH, scaler=scaler)
        prediction_value = int(raw_prediction[0])
        return {"prediction": prediction_value}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {exc}",
        ) from exc
