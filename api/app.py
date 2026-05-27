# =========================================================
# FASTAPI BACKEND
# SaaS Churn Intelligence API
# =========================================================


# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================

from fastapi import FastAPI

import pandas as pd
import joblib

from pydantic import BaseModel

import uvicorn


# =========================================================
# 2. LOAD MODEL
# =========================================================

model = joblib.load(

    r"D:\DA Projects\Customer Churn  Retention Analytics portfolio project\models\xgb_churn_model.pkl"

)

print("Model Loaded Successfully")


# =========================================================
# 3. CREATE FASTAPI APP
# =========================================================

app = FastAPI(

    title="SaaS Churn Intelligence API",

    description="Predict customer churn, CLV and revenue at risk",

    version="1.0"

)


# =========================================================
# 4. INPUT SCHEMA
# =========================================================

class CustomerData(BaseModel):

    industry: str
    country: str
    referral_source: str
    plan_tier: str

    seats: int

    is_trial: bool

    tenure_days: int
    tenure_months: float

    avg_mrr: float
    avg_arr: float

    total_upgrades: int
    total_downgrades: int

    auto_renew_rate: float

    total_usage_count: int
    avg_usage_duration: float
    total_errors: int

    unique_features_used: float

    total_tickets: int

    avg_resolution_time: float

    avg_first_response_time: float

    avg_satisfaction_score: float

    total_escalations: int

    total_refund_amount: float

    prior_upgrades_before_churn: int
    prior_downgrades_before_churn: int

    reactivation_count: int

    usage_per_seat: float
    error_rate: float
    escalation_rate: float
    revenue_per_seat: float


# =========================================================
# 5. ROOT ENDPOINT
# =========================================================

@app.get("/")

def home():

    return {

        "message": "SaaS Churn Intelligence API Running"

    }


# =========================================================
# 6. PREDICTION ENDPOINT
# =========================================================

@app.post("/predict")

def predict_churn(data: CustomerData):

    # Convert input to dataframe

    input_df = pd.DataFrame([data.dict()])

    # Predict churn probability

    churn_probability = model.predict_proba(input_df)[0][1]

    # CLV estimation

    adjusted_prob = max(churn_probability, 0.01)

    estimated_clv = (

        input_df["avg_mrr"].iloc[0] /
        adjusted_prob

    )

    # Revenue at risk

    revenue_at_risk = (

        churn_probability *
        estimated_clv

    )

    # Risk segment

    if churn_probability < 0.33:

        risk_segment = "Low Risk"

    elif churn_probability < 0.66:

        risk_segment = "Medium Risk"

    else:

        risk_segment = "High Risk"

    return {

        "churn_probability": round(float(churn_probability), 4),

        "estimated_clv": round(float(estimated_clv), 2),

        "revenue_at_risk": round(float(revenue_at_risk), 2),

        "risk_segment": risk_segment

    }


# =========================================================
# 7. RUN SERVER
# =========================================================

if __name__ == "__main__":

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000

    )