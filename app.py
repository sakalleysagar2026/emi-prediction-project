import streamlit as st
import requests

st.title("EMI Prediction App")

# Input fields
income = st.number_input("Income", value=50000.0)
loan = st.number_input("Loan Amount", value=500000.0)
term = st.number_input("Loan Term (months)", value=120.0)
credit = st.number_input("Credit Score", value=750.0)
rate = st.number_input("Interest Rate", value=9.0)
existing = st.number_input("Existing EMI", value=5000.0)

# Button
if st.button("Predict EMI"):

    url = "http://127.0.0.1:8001/predict"   # ✅ USE NEW PORT

    data = {
        "Income": income,
        "Loan_Amount": loan,
        "Loan_Term_Months": term,
        "Credit_Score": credit,
        "Interest_Rate": rate,
        "Existing_EMI": existing
    }

    try:
        response = requests.post(url, json=data)

        if response.status_code == 200:
            result = response.json()

            if "Predicted_EMI" in result:
                st.success(f"Predicted EMI: ₹{result['Predicted_EMI']}")
            else:
                st.error(result)

        else:
            st.error(f"API Error: {response.status_code}")

    except Exception as e:
        st.error(f"Connection Error: {e}")