import streamlit as st
import pandas as pd
import os
import pickle
import plotly.express as px
from src.batch_predict import batch_predict

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Indian Telecom AI Churn Intelligence",
    page_icon="📡",
    layout="wide"
)

# ---------------------------------------------------
# LIGHT GRADIENT THEME
# ---------------------------------------------------

st.markdown("""
<style>

.stApp {
background: linear-gradient(
135deg,
#f8fafc 0%,
#eef2ff 35%,
#ecfeff 70%,
#f0fdf4 100%
);
}

h1,h2,h3{
color:#1e293b;
}

p,span,label{
color:#334155 !important;
}

[data-testid="metric-container"]{
background:white;
border-radius:14px;
padding:18px;
border:1px solid #e2e8f0;
}

[data-testid="stFileUploader"]{
background:white;
border-radius:14px;
border:1px solid #e2e8f0;
padding:20px;
}

[data-testid="stFileUploader"] section{
background:#f8fafc !important;
color:#334155 !important;
}

[data-testid="stFileUploader"] button{
background:white !important;
color:#334155 !important;
border:1px solid #e2e8f0 !important;
border-radius:8px !important;
}

[data-testid="stFileUploader"] button:hover{
background:#f1f5f9 !important;
}

.stDataFrame table{
background:white !important;
}

.stDataFrame th{
background:#f1f5f9 !important;
color:#1e293b !important;
}

.stDataFrame td{
color:#1e293b !important;
}

.stButton > button{
background: linear-gradient(90deg,#60a5fa,#a78bfa);
color:white;
border-radius:10px;
height:3em;
font-weight:600;
border:none;
}

.stButton > button:hover{
background: linear-gradient(90deg,#3b82f6,#8b5cf6);
}

.stDownloadButton > button{
background:white;
color:#1e293b;
border:1px solid #e2e8f0;
border-radius:10px;
height:3em;
font-weight:500;
}

.stDownloadButton > button:hover{
background:#f1f5f9;
}

hr{
border:none;
border-top:1px solid #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR,"models","churn_model.pkl")

with open(model_path,"rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
expected_features = model_data["features"]

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.title("📡 Indian Telecom AI Churn Intelligence")
st.caption("Predict customer churn risk using machine learning insights.")

st.markdown("---")

# ---------------------------------------------------
# TEMPLATE DOWNLOAD
# ---------------------------------------------------

st.subheader("Upload Customer Dataset")

st.download_button(
label="Download Template CSV",
data=pd.DataFrame(columns=expected_features).to_csv(index=False),
file_name="template.csv",
mime="text/csv"
)

uploaded_file = st.file_uploader(
"Upload Customer CSV",
type=["csv"]
)

# ---------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Data Preview")
    st.dataframe(df.head(),use_container_width=True)

    if st.button("Run Churn Prediction"):

        results = batch_predict(df)

        def risk_segment(prob):
            if prob < 0.3:
                return "Low Risk"
            elif prob < 0.6:
                return "Medium Risk"
            else:
                return "High Risk"

        results["Risk_Category"] = results["Churn_Probability"].apply(risk_segment)

        churn_count = (results["Churn_Prediction"]=="Yes").sum()
        total = len(results)
        churn_rate = (churn_count/total)*100

        st.markdown("## Executive Dashboard")

        col1,col2,col3 = st.columns(3)

        col1.metric("Total Customers",total)
        col2.metric("Likely to Churn",churn_count)
        col3.metric("Churn Rate",f"{churn_rate:.2f}%")

        st.markdown("---")

        colA,colB = st.columns(2)

        # ------------------------------------------------
        # PIE CHART
        # ------------------------------------------------

        churn_counts = results["Churn_Prediction"].value_counts().reset_index()
        churn_counts.columns=["Churn","Customers"]

        fig_pie = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.55,
            color="Churn",
            color_discrete_map={
                "Yes":"#ef4444",
                "No":"#22c55e"
            }
        )

        fig_pie.update_traces(textfont=dict(color="#111827"))

        fig_pie.update_layout(
            title=dict(text="Customer Churn Distribution",font=dict(color="#111827")),
            legend=dict(font=dict(color="#111827")),
            paper_bgcolor="rgba(0,0,0,0)"
        )

        colA.plotly_chart(fig_pie,use_container_width=True)

        # ------------------------------------------------
        # RISK BAR CHART
        # ------------------------------------------------

        risk_counts = results["Risk_Category"].value_counts().reset_index()
        risk_counts.columns=["Risk","Customers"]

        fig_bar = px.bar(
            risk_counts,
            x="Risk",
            y="Customers",
            color="Risk",
            color_discrete_map={
                "Low Risk":"#22c55e",
                "Medium Risk":"#f59e0b",
                "High Risk":"#ef4444"
            }
        )

        fig_bar.update_layout(
            title=dict(text="Customer Risk Segmentation",font=dict(color="#111827")),
            xaxis=dict(
                title=dict(text="Risk",font=dict(color="#111827")),
                tickfont=dict(color="#111827")
            ),
            yaxis=dict(
                title=dict(text="Customers",font=dict(color="#111827")),
                tickfont=dict(color="#111827")
            ),
            legend=dict(font=dict(color="#111827")),
            paper_bgcolor="rgba(0,0,0,0)"
        )

        colB.plotly_chart(fig_bar,use_container_width=True)

        st.markdown("---")

        # ------------------------------------------------
        # FEATURE IMPORTANCE
        # ------------------------------------------------

        if hasattr(model,"feature_importances_"):

            importance_df = pd.DataFrame({
                "Feature": expected_features,
                "Importance": model.feature_importances_
            }).sort_values(by="Importance",ascending=False).head(10)

            fig_imp = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Blues"
            )

            fig_imp.update_layout(
                title=dict(text="Top Features Influencing Churn",font=dict(color="#111827")),
                xaxis=dict(
                    title=dict(text="Importance",font=dict(color="#111827")),
                    tickfont=dict(color="#111827")
                ),
                yaxis=dict(
                    title=dict(text="Feature",font=dict(color="#111827")),
                    tickfont=dict(color="#111827")
                ),
                coloraxis_colorbar=dict(
                    title=dict(text="Importance",font=dict(color="#111827")),
                    tickfont=dict(color="#111827")
                ),
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig_imp,use_container_width=True)

        st.markdown("---")

        st.subheader("Prediction Results")
        st.dataframe(results,use_container_width=True)

        st.download_button(
            label="Download Predictions CSV",
            data=results.to_csv(index=False),
            file_name="churn_predictions.csv",
            mime="text/csv"
        )

        st.success("Prediction Completed Successfully 🚀")