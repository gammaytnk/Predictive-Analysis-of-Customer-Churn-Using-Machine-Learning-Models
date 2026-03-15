import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("models/churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
encoders = model_data["encoders"]
features = model_data["features"]
model_name = model_data["model_name"]

st.set_page_config(page_title="Indian Telecom Churn Prediction", layout="centered")

st.title("📞 Indian Telecom Customer Churn Prediction")
st.markdown(
    "Predict whether a telecom customer is likely to **churn** using Machine Learning."
)

st.subheader(f"Model Used: {model_name}")

# -------------------------
# User Inputs
# -------------------------
gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.slider("Tenure (months)", 0, 72, 12)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

monthly_charges = st.number_input("Monthly Charges (₹)", min_value=0.0, value=500.0)
total_charges = st.number_input("Total Charges (₹)", min_value=0.0, value=5000.0)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Churn"):
    input_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame([input_data])

    # Encode categorical values
    for col, encoder in encoders.items():
        input_df[col] = encoder.transform(input_df[col])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][prediction]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to CHURN (Confidence: {probability:.2%})")
    else:
        st.success(f"✅ Customer is NOT likely to churn (Confidence: {probability:.2%})")
