# SaaS Churn Intelligence Platform

An end-to-end machine learning project focused on predicting customer churn, estimating customer lifetime value (CLV), and identifying revenue at risk for SaaS businesses.

This project was built to simulate a real-world SaaS analytics system where product, support, and business teams can proactively identify customers likely to churn and take retention actions before revenue is lost.

The platform combines:
- Machine Learning
- Explainable AI
- Business Intelligence
- FastAPI APIs
- Interactive Dashboards

---

# Project Overview

Customer churn is one of the biggest problems for subscription-based companies. Losing customers directly impacts monthly recurring revenue (MRR), growth, and profitability.

The goal of this project is to:
- predict which customers are likely to churn,
- estimate the financial value of customers,
- identify high-risk revenue accounts,
- and provide explainable insights into churn behavior.

This project uses multiple SaaS datasets including:
- customer accounts,
- subscriptions,
- feature usage,
- support tickets,
- and churn events.

These datasets were combined into a customer-level analytics system through feature engineering and machine learning pipelines.

---

# Features

## Customer Churn Prediction
Predicts the probability of a customer churning using:
- usage behavior,
- support interactions,
- subscription details,
- and engagement metrics.

---

## Explainable AI with SHAP
The platform provides explainable AI insights using SHAP values to understand:
- which features increase churn risk,
- which customers are at highest risk,
- and what business factors influence retention.

---

## Customer Lifetime Value (CLV)

A simplified SaaS CLV estimation model was implemented using:

CLV ≈ ARPU / Churn Probability

This helps estimate the long-term value of customers.

---

## Revenue at Risk Analysis

Revenue-at-risk was calculated using:

Revenue At Risk = Churn Probability × CLV

This allows businesses to prioritize high-value customers who are likely to churn.

---

## Risk Segmentation

Customers are grouped into:
- Low Risk
- Medium Risk
- High Risk

This segmentation can help customer success and retention teams focus on the right accounts.

---

## FastAPI Backend
A production-style FastAPI backend was built to:
- serve churn predictions,
- estimate CLV,
- and calculate revenue-at-risk through APIs.

Interactive Swagger documentation is also available.

---

## Streamlit Dashboard
An interactive Streamlit dashboard was created for:
- churn analytics,
- KPI monitoring,
- risk visualization,
- and live customer prediction.

---

# Tech Stack

## Languages & Libraries
- Python
- Pandas
- NumPy

## Machine Learning
- Scikit-learn
- XGBoost
- SMOTE (imbalanced-learn)

## Explainable AI
- SHAP

## Visualization
- Matplotlib
- Seaborn
- Plotly

## Backend
- FastAPI
- Uvicorn

## Dashboard
- Streamlit

---

# Machine Learning Workflow

The project followed a complete ML workflow:

1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. Class Imbalance Handling
7. Explainability Analysis
8. CLV & Revenue Analytics
9. API Development
10. Dashboard Development

---

# Models Used

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline model |
| Random Forest | Ensemble learning |
| XGBoost | Final prediction model |

---

# Handling Imbalanced Data

Since churn datasets are naturally imbalanced, SMOTE oversampling was used to improve minority class prediction performance.

This helped improve churn recall and made the prediction system more realistic for production use.

---

# Important Engineered Features

Some important engineered features include:
- usage_per_seat
- error_rate
- escalation_rate
- avg_resolution_time
- total_escalations
- revenue_per_seat
- total_usage_count
- referral_source
- reactivation_count

These features helped capture customer engagement and behavioral patterns.

---

# Business Insights

The analysis revealed several useful business insights:

- Customers with high support escalations tend to churn more.
- Error-heavy customer experiences correlate with higher churn probability.
- Enterprise customers contribute a major portion of revenue-at-risk.
- Referral source quality significantly impacts customer retention.
- High-MRR customers require proactive retention strategies.

---

# Project Structure

```bash
SaaS-Churn-Intelligence-Platform/
│
├── data/
├── notebooks/
├── models/
├── api/
├── dashboard/
├── requirements.txt
└── README.md
```

---

# How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/yourusername/SaaS-Churn-Intelligence-Platform.git
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

### Windows
```bash
venv\Scripts\activate
```

### Mac/Linux
```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run FastAPI Backend

```bash
uvicorn api.app:app --reload
```

Open:
```bash
http://127.0.0.1:8000/docs
```

---

## 5. Run Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

---

# Example API Output

```json
{
  "churn_probability": 0.1127,
  "estimated_clv": 31043.49,
  "revenue_at_risk": 3500,
  "risk_segment": "Low Risk"
}
```

---

# Future Improvements

Some future improvements that can be added:
- Real-time prediction pipelines
- Docker deployment
- Cloud hosting
- Advanced deep learning models
- Automated retention recommendations
- Customer sentiment analysis
- LLM-based churn reasoning

---

# Skills Demonstrated

This project demonstrates:
- Data Analytics
- Machine Learning
- Explainable AI
- Feature Engineering
- Business Intelligence
- API Development
- Dashboard Development
- End-to-End ML System Design

---

# Author

Rishi Verma

AI/ML Enthusiast | Data Analytics | Explainable AI | SaaS Intelligence Systems

---

# Final Note

This project was designed to simulate how real SaaS companies use machine learning and analytics to reduce churn and protect revenue.

Instead of focusing only on prediction accuracy, the system combines:
- churn prediction,
- explainability,
- customer value estimation,
- and business prioritization

to create a complete SaaS intelligence platform.
