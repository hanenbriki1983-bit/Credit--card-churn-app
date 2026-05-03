import json

import streamlit as st

from predict import predict_customer


st.set_page_config(page_title="Card Churn Assistant", page_icon=":credit_card:", layout="wide")


def risk_level(prob_attrited: float) -> str:
    if prob_attrited >= 0.7:
        return "High Risk"
    if prob_attrited >= 0.4:
        return "Medium Risk"
    return "Low Risk"


def load_sample() -> dict:
    try:
        with open("data/sample_customer.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "Customer_Age": 45,
            "Gender": "F",
            "Dependent_count": 3,
            "Education_Level": "Graduate",
            "Marital_Status": "Married",
            "Income_Category": "$40K - $60K",
            "Card_Category": "Blue",
            "Months_on_book": 39,
            "Total_Relationship_Count": 5,
            "Months_Inactive_12_mon": 1,
            "Contacts_Count_12_mon": 3,
            "Credit_Limit": 12691.0,
            "Total_Revolving_Bal": 777,
            "Avg_Open_To_Buy": 11914.0,
            "Total_Amt_Chng_Q4_Q1": 1.335,
            "Total_Trans_Amt": 1144,
            "Total_Trans_Ct": 42,
        }


sample = load_sample()

st.title("Credit Card Churn Prediction")
st.caption("Better business-style scoring view for one customer profile.")

with st.sidebar:
    st.subheader("Model")
    st.info("RandomForest churn model")
    fill_sample = st.checkbox("Use sample defaults", value=True)

if fill_sample:
    base = sample
else:
    base = {}

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Customer")
    customer_age = st.number_input("Customer Age", min_value=18, max_value=100, value=int(base.get("Customer_Age", 45)))
    gender = st.selectbox("Gender", options=["F", "M"], index=0 if base.get("Gender", "F") == "F" else 1)
    dependent_count = st.number_input("Dependents", min_value=0, max_value=10, value=int(base.get("Dependent_count", 2)))
    education = st.selectbox(
        "Education Level",
        options=["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate", "Unknown"],
        index=["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate", "Unknown"].index(
            base.get("Education_Level", "Graduate")
            if base.get("Education_Level", "Graduate") in ["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate", "Unknown"]
            else "Unknown"
        ),
    )
    marital = st.selectbox(
        "Marital Status",
        options=["Single", "Married", "Divorced", "Unknown"],
        index=["Single", "Married", "Divorced", "Unknown"].index(
            base.get("Marital_Status", "Married") if base.get("Marital_Status", "Married") in ["Single", "Married", "Divorced", "Unknown"] else "Unknown"
        ),
    )
    income = st.selectbox(
        "Income Category",
        options=["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"],
        index=["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"].index(
            base.get("Income_Category", "$40K - $60K")
            if base.get("Income_Category", "$40K - $60K") in ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"]
            else "Unknown"
        ),
    )
    card = st.selectbox(
        "Card Category",
        options=["Blue", "Silver", "Gold", "Platinum"],
        index=["Blue", "Silver", "Gold", "Platinum"].index(base.get("Card_Category", "Blue"))
        if base.get("Card_Category", "Blue") in ["Blue", "Silver", "Gold", "Platinum"]
        else 0,
    )

with col2:
    st.subheader("Relationship")
    months_on_book = st.number_input("Months on Book", min_value=1, max_value=120, value=int(base.get("Months_on_book", 36)))
    total_relationship_count = st.number_input(
        "Total Relationship Count", min_value=1, max_value=10, value=int(base.get("Total_Relationship_Count", 5))
    )
    months_inactive = st.number_input("Months Inactive (12m)", min_value=0, max_value=12, value=int(base.get("Months_Inactive_12_mon", 1)))
    contacts_12 = st.number_input("Contacts Count (12m)", min_value=0, max_value=20, value=int(base.get("Contacts_Count_12_mon", 3)))
    total_trans_ct = st.number_input("Total Transaction Count", min_value=0, max_value=500, value=int(base.get("Total_Trans_Ct", 42)))
    total_trans_amt = st.number_input("Total Transaction Amount", min_value=0.0, value=float(base.get("Total_Trans_Amt", 1144.0)))
    total_amt_chng = st.number_input("Amount Change Q4/Q1", min_value=0.0, value=float(base.get("Total_Amt_Chng_Q4_Q1", 1.335)))

with col3:
    st.subheader("Credit")
    credit_limit = st.number_input("Credit Limit", min_value=0.0, value=float(base.get("Credit_Limit", 12691.0)))
    revolving_bal = st.number_input("Total Revolving Balance", min_value=0.0, value=float(base.get("Total_Revolving_Bal", 777.0)))
    open_to_buy = st.number_input("Avg Open To Buy", min_value=0.0, value=float(base.get("Avg_Open_To_Buy", 11914.0)))
    total_ct_chng = st.number_input("Transaction Count Change Q4/Q1", min_value=0.0, value=float(base.get("Total_Ct_Chng_Q4_Q1", 0.7)))
    avg_util = st.number_input("Avg Utilization Ratio", min_value=0.0, max_value=1.5, value=float(base.get("Avg_Utilization_Ratio", 0.061)))

payload = {
    "Customer_Age": customer_age,
    "Gender": gender,
    "Dependent_count": dependent_count,
    "Education_Level": education,
    "Marital_Status": marital,
    "Income_Category": income,
    "Card_Category": card,
    "Months_on_book": months_on_book,
    "Total_Relationship_Count": total_relationship_count,
    "Months_Inactive_12_mon": months_inactive,
    "Contacts_Count_12_mon": contacts_12,
    "Credit_Limit": credit_limit,
    "Total_Revolving_Bal": revolving_bal,
    "Avg_Open_To_Buy": open_to_buy,
    "Total_Amt_Chng_Q4_Q1": total_amt_chng,
    "Total_Trans_Amt": total_trans_amt,
    "Total_Trans_Ct": total_trans_ct,
    "Total_Ct_Chng_Q4_Q1": total_ct_chng,
    "Avg_Utilization_Ratio": avg_util,
}

predict_clicked = st.button("Predict Churn Risk", type="primary", use_container_width=True)

if predict_clicked:
    try:
        result = predict_customer(payload)
        p_existing = float(result.get("probability_existing_customer", 0.0))
        p_attrited = float(result.get("probability_attrited_customer", 1.0 - p_existing))
        level = risk_level(p_attrited)

        st.subheader("Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Status", result.get("prediction_label", "-"))
        m2.metric("Attrition Risk", f"{p_attrited * 100:.1f}%")
        m3.metric("Risk Level", level)

        st.progress(max(0.0, min(1.0, p_attrited)))
        st.caption("Attrition risk bar")

        with st.expander("Input JSON used for prediction"):
            st.json(payload)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
