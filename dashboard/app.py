# =========================================================
# STREAMLIT DASHBOARD
# SaaS Churn Intelligence Platform
# =========================================================


# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================

import streamlit as st

import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

import joblib

from PIL import Image


# =========================================================
# 2. PAGE CONFIG
# =========================================================

st.set_page_config(

    page_title="SaaS Churn Intelligence Platform",

    layout="wide",

    page_icon="📊"

)


# =========================================================
# 3. LOAD DATA
# =========================================================

df = pd.read_csv(

    r"D:\DA Projects\Customer Churn  Retention Analytics portfolio project\data\processed\customer_risk_analysis.csv"

)

model = joblib.load(

    r"D:\DA Projects\Customer Churn  Retention Analytics portfolio project\models\xgb_churn_model.pkl"

)

# Remove unnamed columns if any

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]


# =========================================================
# 4. TITLE
# =========================================================

st.title("📊 SaaS Churn Intelligence Platform")

st.markdown("""

AI-powered customer churn prediction, CLV estimation,
and revenue-at-risk analytics system.

""")


# =========================================================
# 5. KPI METRICS
# =========================================================

total_customers = len(df)

avg_churn_probability = df["churn_probability"].mean()

total_revenue_risk = df["revenue_at_risk"].sum()

avg_clv = df["estimated_clv"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(

    "Total Customers",
    f"{total_customers}"

)

col2.metric(

    "Avg Churn Probability",
    f"{avg_churn_probability:.2%}"

)

col3.metric(

    "Total Revenue At Risk",
    f"${total_revenue_risk:,.0f}"

)

col4.metric(

    "Average CLV",
    f"${avg_clv:,.0f}"

)


# =========================================================
# 6. CHURN RISK DISTRIBUTION
# =========================================================

st.subheader("Customer Risk Segmentation")

risk_counts = df["risk_segment"].value_counts().reset_index()

risk_counts.columns = ["Risk Segment", "Count"]

fig = px.pie(

    risk_counts,

    names="Risk Segment",

    values="Count",

    title="Customer Risk Segments"

)

st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 7. REVENUE AT RISK DISTRIBUTION
# =========================================================

st.subheader("Revenue At Risk Distribution")

fig2 = px.histogram(

    df,

    x="revenue_at_risk",

    nbins=30,

    title="Revenue At Risk"

)

st.plotly_chart(fig2, use_container_width=True)


# =========================================================
# 8. MRR VS CHURN PROBABILITY
# =========================================================

st.subheader("MRR vs Churn Probability")

fig3 = px.scatter(

    df,

    x="avg_mrr",

    y="churn_probability",

    color="risk_segment",

    hover_data=[

        "account_id",
        "industry",
        "plan_tier"

    ],

    title="MRR vs Churn Probability"

)

st.plotly_chart(fig3, use_container_width=True)


# =========================================================
# 9. TOP HIGH-RISK CUSTOMERS
# =========================================================

st.subheader("Top High-Risk Customers")

top_risk = df.sort_values(

    by="revenue_at_risk",
    ascending=False

).head(10)

st.dataframe(

    top_risk[[
        "account_id",
        "industry",
        "country",
        "plan_tier",
        "avg_mrr",
        "churn_probability",
        "estimated_clv",
        "revenue_at_risk",
        "risk_segment"
    ]]

)


# =========================================================
# 10. PLAN TIER ANALYSIS
# =========================================================

st.subheader("Plan Tier Analysis")

plan_analysis = df.groupby("plan_tier").agg({

    "churn_probability": "mean",

    "revenue_at_risk": "sum",

    "estimated_clv": "mean"

}).reset_index()

fig4 = px.bar(

    plan_analysis,

    x="plan_tier",

    y="revenue_at_risk",

    color="plan_tier",

    title="Revenue At Risk by Plan Tier"

)

st.plotly_chart(fig4, use_container_width=True)


# =========================================================
# 11. COUNTRY ANALYSIS
# =========================================================

st.subheader("Country Analysis")

country_analysis = df.groupby("country").agg({

    "churn_probability": "mean"

}).reset_index()

fig5 = px.bar(

    country_analysis,

    x="country",

    y="churn_probability",

    color="country",

    title="Average Churn Probability by Country"

)

st.plotly_chart(fig5, use_container_width=True)


# =========================================================
# 12. LIVE PREDICTION SECTION
# =========================================================

st.subheader("Live Customer Churn Prediction")


# =========================================================
# INPUT FORM
# =========================================================

industry = st.selectbox(

    "Industry",

    df["industry"].unique()

)

country = st.selectbox(

    "Country",

    df["country"].unique()

)

referral_source = st.selectbox(

    "Referral Source",

    df["referral_source"].unique()

)

plan_tier = st.selectbox(

    "Plan Tier",

    df["plan_tier"].unique()

)

seats = st.slider(

    "Seats",
    1,
    100,
    10

)

is_trial = st.selectbox(

    "Is Trial",

    [True, False]

)

avg_mrr = st.number_input(

    "Average MRR",

    value=2000.0

)

total_usage_count = st.number_input(

    "Total Usage Count",

    value=1000

)

total_tickets = st.number_input(

    "Total Tickets",

    value=5

)

avg_satisfaction_score = st.slider(

    "Satisfaction Score",

    1.0,
    5.0,
    4.0

)


# =========================================================
# PREDICTION BUTTON
# =========================================================

if st.button("Predict Churn"):

    # Create input dataframe

    input_data = pd.DataFrame({

        "industry": [industry],
        "country": [country],
        "referral_source": [referral_source],
        "plan_tier": [plan_tier],

        "seats": [seats],

        "is_trial": [is_trial],

        "tenure_days": [300],
        "tenure_months": [10],

        "avg_mrr": [avg_mrr],
        "avg_arr": [avg_mrr * 12],

        "total_upgrades": [1],
        "total_downgrades": [0],

        "auto_renew_rate": [1],

        "total_usage_count": [total_usage_count],

        "avg_usage_duration": [3000],

        "total_errors": [10],

        "unique_features_used": [15],

        "total_tickets": [total_tickets],

        "avg_resolution_time": [5],

        "avg_first_response_time": [30],

        "avg_satisfaction_score": [avg_satisfaction_score],

        "total_escalations": [1],

        "total_refund_amount": [0],

        "prior_upgrades_before_churn": [0],
        "prior_downgrades_before_churn": [0],

        "reactivation_count": [0],

        "usage_per_seat": [

            total_usage_count / (seats + 1)

        ],

        "error_rate": [0.01],

        "escalation_rate": [0.1],

        "revenue_per_seat": [

            avg_mrr / (seats + 1)

        ]

    })

    # Prediction

    churn_probability = model.predict_proba(

        input_data

    )[0][1]

    # CLV

    adjusted_prob = max(

        churn_probability,
        0.01

    )

    estimated_clv = (

        avg_mrr / adjusted_prob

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

    # Display results

    st.success("Prediction Completed")

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Churn Probability",

        f"{churn_probability:.2%}"

    )

    c2.metric(

        "Estimated CLV",

        f"${estimated_clv:,.0f}"

    )

    c3.metric(

        "Revenue At Risk",

        f"${revenue_at_risk:,.0f}"

    )

    st.subheader(f"Risk Segment: {risk_segment}")


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""

Built with:
- Python
- Streamlit
- XGBoost
- SHAP
- FastAPI

""")