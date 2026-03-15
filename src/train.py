import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report
import os

from acquire import load_data
from preprocess import preprocess_data


def train_models():
    # Load & preprocess data
    df = load_data()
    df, encoders = preprocess_data(df)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle class imbalance
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    print("After SMOTE class distribution:")
    print(np.bincount(y_train_sm))

    # -------------------------
    # Random Forest
    # -------------------------
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_sm, y_train_sm)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)

    print("\nRandom Forest Accuracy:", rf_acc)
    print(classification_report(y_test, rf_pred))

    # -------------------------
    # XGBoost
    # -------------------------
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    xgb.fit(X_train_sm, y_train_sm)
    xgb_pred = xgb.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_pred)

    print("\nXGBoost Accuracy:", xgb_acc)
    print(classification_report(y_test, xgb_pred))

    # -------------------------
    # Select Best Model
    # -------------------------
    if xgb_acc > rf_acc:
        best_model = xgb
        model_name = "XGBoost"
        best_acc = xgb_acc
    else:
        best_model = rf
        model_name = "RandomForest"
        best_acc = rf_acc

    print(f"\n✅ Best Model: {model_name} (Accuracy: {best_acc:.4f})")

    # Save best model
    os.makedirs("../models", exist_ok=True)

    with open("../models/churn_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "encoders": encoders,
                "features": X.columns.tolist(),
                "model_name": model_name
            },
            f
        )


if __name__ == "__main__":
    train_models()
