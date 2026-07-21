import pickle
import pandas as pd
from explain import ChurnExplainer   
from strategy import RetentionStrategy

# Load model
with open("../models/churn_model.pkl", "rb") as f:
    data = pickle.load(f)

model = data['model']
encoders = data['encoders']
feature_names = data['features']

# Input data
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

# Apply encoders
for col, encoder in encoders.items():
    df[col] = encoder.transform(df[col])

# Ensure correct column order
df = df[feature_names]

# Prediction
prediction = model.predict(df)
probability = model.predict_proba(df)[0][1]   # NEW

print("Churn Prediction:", "Yes" if prediction[0] == 1 else "No")
print(f"Churn Probability: {probability:.2f}")

# ---------- SHAP EXPLANATION ----------
explainer = ChurnExplainer("../models/churn_model.pkl")
explanations = explainer.explain(df)

print("\nTop Reasons:")
for feature, value in explanations[0]:
    direction = "increases" if value > 0 else "decreases"
    print(f"{feature} → {direction} churn")

# ---------- STRATEGY ----------
strategy_engine = RetentionStrategy()
action = strategy_engine.suggest(
    probability,
    input_data,
    explanations[0]   # pass top features
)

print("\nSuggested Action:")
print(action)