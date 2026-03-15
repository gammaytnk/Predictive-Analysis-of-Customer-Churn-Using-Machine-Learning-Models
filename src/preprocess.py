import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    # Drop customerID
    df = df.drop(columns=["customerID"])
    
    # Fix TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.fillna(0, inplace=True)
    
    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    
    # Encode categorical columns
    cat_cols = df.select_dtypes(include="object").columns
    encoders = {}
    
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    return df, encoders
