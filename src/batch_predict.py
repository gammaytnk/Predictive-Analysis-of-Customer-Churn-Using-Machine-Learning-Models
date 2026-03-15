import pandas as pd
import os
import pickle

def load_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "churn_model.pkl")

    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    return model_data


def batch_predict(input_df):
    model_data = load_model()
    model = model_data["model"]
    encoders = model_data["encoders"]
    expected_features = model_data["features"]

    df = input_df.copy()

    # 🔹 Check missing columns
    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # 🔹 Reorder columns to match training
    df = df[expected_features]

    # 🔹 Convert numeric fields safely
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df.fillna(0, inplace=True)

    # 🔹 Encode categorical features
    for col, encoder in encoders.items():
        if col in df.columns:
            df[col] = encoder.transform(df[col])

    predictions = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]

    input_df["Churn_Prediction"] = ["Yes" if p == 1 else "No" for p in predictions]
    input_df["Churn_Probability"] = probabilities

    return input_df