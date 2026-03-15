import pickle
import pandas as pd

with open("../models/churn_model.pkl", "rb") as f:
    model, encoders, feature_names = pickle.load(f)

input_data = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 5,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'Yes',
    'StreamingMovies': 'Yes',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 85.0,
    'TotalCharges': 450.0
}

df = pd.DataFrame([input_data])

for col, encoder in encoders.items():
    df[col] = encoder.transform(df[col])

prediction = model.predict(df)
print("Churn Prediction:", "Yes" if prediction[0] == 1 else "No")
