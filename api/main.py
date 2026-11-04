import pandas as pd
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict import load_model


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecom customer may churn",
    version="1.0.0"
)


class CustomerFeatures(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@lru_cache
def get_model():

    return load_model()


@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/model-info")
def model_info():

    return {
        "model": "Customer Churn Prediction",
        "algorithm": "Best model selected during training"
    }


@app.post("/predict")
def predict(customer: CustomerFeatures):

    try:

        model = get_model()

        customer_data = pd.DataFrame([customer.model_dump()])

        prediction = int(model.predict([customer_data])[0])

        probability = float(
            model.predict_proba([customer_data])[0][1]
        )

        result = "Yes" if prediction == 1 else "No"

        return {
            "churn_prediction": result,
            "churn_probability": round(probability, 4),
            "message": (
                "Customer is likely to churn"
                if prediction == 1
                else "Customer is likely to stay"
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )