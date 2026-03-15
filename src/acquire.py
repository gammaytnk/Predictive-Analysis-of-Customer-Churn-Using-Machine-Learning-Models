import pandas as pd
import os

def load_data():
    """
    Load Indian Telecom Customer Churn dataset from CSV
    """
    data_path = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError("Dataset not found in data folder.")
    
    df = pd.read_csv(data_path)
    return df
