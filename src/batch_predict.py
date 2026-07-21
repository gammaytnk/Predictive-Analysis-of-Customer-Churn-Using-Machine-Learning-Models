import pandas as pd
import os
import pickle
from explain import ChurnExplainer
from strategy import RetentionStrategy
from cost_benefit import CostBenefitAnalyzer
from simulation import WhatIfSimulator
from intervention_model import InterventionModel
import time
import psutil
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def load_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "churn_model.pkl")

    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    return model_data, model_path

def batch_predict(input_df):
    start_time = time.perf_counter()
    process = psutil.Process()
    cpu_before = psutil.cpu_percent(interval=1)
    mem_before = process.memory_info().rss / (1024 * 1024)  # MB
    model_data, model_path = load_model()

    model = model_data["model"]
    encoders = model_data["encoders"]
    expected_features = model_data["features"]

    explainer = ChurnExplainer(model_path)
    strategy_engine = RetentionStrategy()
    cost_engine = CostBenefitAnalyzer()
    simulator = WhatIfSimulator()
    intervention_model = InterventionModel()

    end_time = time.perf_counter()

    cpu_after = psutil.cpu_percent(interval=1)
    mem_after = process.memory_info().rss / (1024 * 1024)

    execution_time = end_time - start_time
    response_time = execution_time

    cpu_usage = cpu_after
    memory_usage = mem_after

    df = input_df.copy()

    # -------- VALIDATION --------
    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df[expected_features]

    # -------- CLEANING --------
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df.fillna(0, inplace=True)

    # -------- ENCODING --------
    for col, encoder in encoders.items():
        if col in df.columns:
            df[col] = encoder.transform(df[col])

    # -------- PREDICTIONS --------
    predictions = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]

    # ===== CHURN MODEL METRICS =====
    if "Churn" in input_df.columns:

     y_true = input_df["Churn"].map({"Yes": 1, "No": 0})
     y_pred = predictions

     churn_accuracy = accuracy_score(y_true, y_pred)
     churn_precision = precision_score(y_true, y_pred)
     churn_recall = recall_score(y_true, y_pred)
     churn_f1 = f1_score(y_true, y_pred)
     churn_cm = confusion_matrix(y_true, y_pred)

    else:
     churn_accuracy = churn_precision = churn_recall = churn_f1 = 0
     churn_cm = [[0, 0], [0, 0]]

    explanations = []
    for i in range(len(df)):
        if probabilities[i] > 0.6:
            explanations.append(explainer.explain(df.iloc[[i]])[0])
        else:
            explanations.append([])

    actions, risks, reasons_list = [], [], []
    costs, values, losses, benefits, decisions = [], [], [], [], []
    new_probs, revenues_saved = [], []

    for i in range(len(df)):
        prob = probabilities[i]

        # -------- RISK SEGMENTATION (FULL DATASET) --------
        if prob >= 0.75:
            risk = "High Risk"
        elif prob >= 0.4:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        risks.append(risk)

        # Reasons
        if explanations[i]:
            top_feats = [feat for feat, _ in explanations[i]]
        else:
            top_feats = ["Low impact"]

        reasons_list.append(", ".join(top_feats))

        # Action
        action = strategy_engine.suggest(
            prob,
            input_df.iloc[i].to_dict(),
            explanations[i]
        )
        actions.append(action)

        # Cost-benefit
        cost_result = cost_engine.calculate(
            prob,
            input_df.iloc[i].to_dict(),
            action
        )

        costs.append(cost_result["Retention_Cost"])
        values.append(cost_result["Customer_Value"])
        losses.append(cost_result["Expected_Loss"])
        benefits.append(cost_result["Net_Benefit"])
        decisions.append(cost_result["Decision"])

        # Simulation
        sim_result = simulator.simulate(
            prob,
            input_df.iloc[i].to_dict(),
            action
        )

        new_probs.append(sim_result["New_Churn_Probability"])
        revenues_saved.append(sim_result["Revenue_Saved"])

    # -------- STORE RESULTS --------

    input_df["Churn_Prediction"] = ["Yes" if p == 1 else "No" for p in predictions]
    input_df["Churn_Probability"] = probabilities.round(4)
    temp_df = input_df.copy()
    input_df["Success_Prob"] = intervention_model.predict_success(temp_df) 
  
    # ===== INTERVENTION MODEL METRICS =====
    y_true_int = (input_df["Churn_Probability"] < 0.6).astype(int)
    y_pred_int = (input_df["Success_Prob"] > 0.5).astype(int)

    int_accuracy = accuracy_score(y_true_int, y_pred_int)
    int_precision = precision_score(y_true_int, y_pred_int)
    int_recall = recall_score(y_true_int, y_pred_int)
    int_f1 = f1_score(y_true_int, y_pred_int)
    int_cm = confusion_matrix(y_true_int, y_pred_int)
    input_df["Risk_Level"] = risks
    input_df["Top_Reasons"] = reasons_list
    input_df["Suggested_Action"] = actions

    input_df["Retention_Cost"] = costs
    input_df["Customer_Value"] = values
    input_df["Expected_Loss"] = losses
    input_df["Net_Benefit"] = benefits
    input_df["Decision"] = decisions

    input_df["New_Churn_Probability"] = new_probs
    input_df["Revenue_Saved"] = revenues_saved

    # -------- PRIORITY --------
    input_df["Priority_Base"] = input_df["Churn_Probability"] * input_df["Net_Benefit"]

    min_score = input_df["Priority_Base"].min()
    max_score = input_df["Priority_Base"].max()

    if max_score != min_score:
        input_df["Priority_Percentage"] = (
            (input_df["Priority_Base"] - min_score) / (max_score - min_score)
        ) * 100
    else:
        input_df["Priority_Percentage"] = 0

    input_df["Priority_Percentage"] = input_df["Priority_Percentage"].round(2)
    input_df.drop(columns=["Priority_Base"], inplace=True)
    # -------- SORT --------
    input_df = input_df.sort_values(by="Priority_Percentage", ascending=False)

    # =====================================================
    # CORRECT SEGMENTATION (FULL DATASET)
    # =====================================================
    high_risk_df = input_df[input_df["Risk_Level"] == "High Risk"].copy()
    medium_risk_df = input_df[input_df["Risk_Level"] == "Medium Risk"].copy()
    low_risk_df = input_df[input_df["Risk_Level"] == "Low Risk"].copy()

    # =====================================================
    # AT-RISK (SEPARATE LOGIC)
    # =====================================================
    at_risk_df = input_df[input_df["Churn_Probability"] >= 0.4].copy()

    # =====================================================
    # ROI-DRIVEN CAMPAIGN SELECTION
    # =====================================================

    input_df["ROI"] = input_df["Net_Benefit"] / input_df["Retention_Cost"]
    input_df["ROI"] = input_df["ROI"].replace([float("inf"), -float("inf")], 0)
    input_df["ROI"] = input_df["ROI"].fillna(0)

    # Define campaign type based on ROI
    def assign_campaign(row):
     if row["ROI"] > 3:
        return "Discount"
     elif row["ROI"] > 1:
        return "Support"
     elif row["ROI"] > 0:
        return "Contract"
     else:
        return "No Action"

    input_df["Campaign_Type"] = input_df.apply(assign_campaign, axis=1)

    # Campaign groups (ONLY meaningful customers)
    discount_campaign_df = input_df[input_df["Campaign_Type"] == "Discount"].copy()
    support_campaign_df = input_df[input_df["Campaign_Type"] == "Support"].copy()
    contract_campaign_df = input_df[input_df["Campaign_Type"] == "Contract"].copy()

    metrics = {
    "churn": {
        "accuracy": churn_accuracy,
        "precision": churn_precision,
        "recall": churn_recall,
        "f1": churn_f1,
        "cm": churn_cm
    },
    "intervention": {
        "accuracy": int_accuracy,
        "precision": int_precision,
        "recall": int_recall,
        "f1": int_f1,
        "cm": int_cm
    },
    "system": {
        "execution_time": execution_time,
        "response_time": response_time,
        "cpu": cpu_usage,
        "memory": memory_usage
    }
}
    return (
     input_df,
     at_risk_df,
     high_risk_df,
     medium_risk_df,
     low_risk_df,
     discount_campaign_df,
      support_campaign_df,
     contract_campaign_df,
     metrics
)