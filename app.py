from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "credit_stress_model.pkl"
FEATURES = ["age","monthly_income","credit_limit","outstanding_balance",
"monthly_credit_payment","monthly_emi","other_monthly_debt",
"late_payments_last_12m","savings_balance","employment_years",
"credit_utilisation","debt_to_income_ratio","payment_ratio"]

st.set_page_config(page_title="Credit Stress Forecasting", page_icon="📊")
st.title("Credit Utilisation and Stress Forecasting")
st.write("Educational machine-learning demonstration using a synthetic practice dataset.")
st.warning("This is not a real credit-risk assessment, financial advice, or a validated prediction tool.")

if not MODEL.exists():
    st.error("Model file not found. First run: python train_model.py")
    st.stop()
model = joblib.load(MODEL)

a,b,c = st.columns(3)
with a:
    age = st.number_input("Age", 18, 100, 28)
    income = st.number_input("Monthly income (₹)", 1000, 10000000, 45000, step=1000)
    limit = st.number_input("Credit limit (₹)", 1000, 10000000, 100000, step=1000)
    balance = st.number_input("Outstanding balance (₹)", 0, 10000000, 55000, step=1000)
with b:
    payment = st.number_input("Monthly credit payment (₹)", 0, 10000000, 6000, step=500)
    emi = st.number_input("Monthly EMI (₹)", 0, 10000000, 5000, step=500)
    other = st.number_input("Other monthly debt (₹)", 0, 10000000, 2000, step=500)
    late = st.number_input("Late payments in last 12 months", 0, 20, 1)
with c:
    savings = st.number_input("Savings balance (₹)", 0, 10000000, 20000, step=1000)
    employment = st.number_input("Years employed", 0, 60, 3)
    util = balance / limit if limit else 0
    dti = (payment + emi + other) / income if income else 0
    payratio = payment / balance if balance else 0
    st.metric("Credit utilisation", f"{util:.1%}")
    st.metric("Debt-to-income", f"{dti:.1%}")

if st.button("Predict financial stress", type="primary"):
    row = pd.DataFrame([dict(age=age, monthly_income=income, credit_limit=limit,
        outstanding_balance=balance, monthly_credit_payment=payment,
        monthly_emi=emi, other_monthly_debt=other, late_payments_last_12m=late,
        savings_balance=savings, employment_years=employment,
        credit_utilisation=util, debt_to_income_ratio=dti, payment_ratio=payratio)], columns=FEATURES)
    result = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    if result:
        st.warning(f"Higher estimated stress category — demo model probability: {probability:.1%}")
    else:
        st.success(f"Lower estimated stress category — demo model probability: {probability:.1%}")
    st.caption("The model was trained on synthetic data with illustrative labels. Do not use this output for real financial decisions.")
