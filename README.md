# Customer Churn Prediction using Machine Learning

## Overview

This project predicts customer churn using Machine Learning and provides an interactive dashboard for customer retention analysis. The application allows businesses to identify customers who are likely to churn, categorize them into risk groups, recommend retention campaigns, and optimize marketing budgets.

## Features

- Customer churn prediction using Random Forest
- Batch prediction from CSV files
- Churn probability calculation
- Risk segmentation (High, Medium, Low)
- Campaign recommendation
- Budget optimization using Knapsack Algorithm
- Interactive Streamlit dashboard
- Download prediction results as CSV

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly

## Dataset

The project uses the **Telco Customer Churn Dataset** containing customer demographic, billing, and service information.

## Project Structure

```
Customer-Churn-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
├── data/
├── models/
├── outputs/
└── src/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction.git
```

Go to the project folder:

```bash
cd Customer-Churn-Prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## Dashboard Modules

- Upload customer dataset
- Customer churn prediction
- Risk segmentation
- Campaign analysis
- Budget optimization
- Business summary dashboard

## Future Enhancements

- Real-time churn prediction
- Deep learning models
- CRM integration
- Deployment on cloud platforms
