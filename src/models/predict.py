import joblib
import pandas as pd


MODEL_PATH = "artifacts/model/model.joblib"


def load_model():

    model = joblib.load(MODEL_PATH)

    return model


def predict_customer(customer_data):

    model = load_model()

    customer_df = pd.DataFrame([customer_data])

    prediction = model.predict(customer_df)[0]

    probability = model.predict_proba(customer_df)[0][1]

    result = "Yes" if prediction == 1 else "No"

    return {
        "churn_prediction": result,
        "churn_probability": round(float(probability), 4)
    }