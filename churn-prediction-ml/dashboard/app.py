import streamlit as st
import requests

st.title("Customer Churn Prediction")

tenure = st.slider("Tenure", 0, 72)
monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")

if st.button("Predict"):
    data = [tenure, monthly, total]

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json=data
    )

    result = response.json()

    if result["prediction"] == 1:
        st.error("Customer will churn")
    else:
        st.success("Customer will stay")
