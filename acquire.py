import pandas as pd
import os

def get_telco_data():
    """
    Loads Telco Customer Churn dataset from CSV
    """
    file_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            "Dataset not found. Please place WA_Fn-UseC_-Telco-Customer-Churn.csv in project folder."
        )
    
    df = pd.read_csv(file_path)
    return df
