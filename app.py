import streamlit as st
import pandas as pd
import sys
import plotly.express as px
import plotly.graph_objects as go
import time
import psutil

sys.path.append("src")
from batch_predict import batch_predict

# =========================================================
#  PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Churn Intelligence Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
#  GLOBAL STYLES
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

:root {
    --lavender:      #C4B5FD;
    --lavender-mid:  #A78BFA;
    --lavender-deep: #7C3AED;
    --sky:           #BAE6FD;
    --sky-mid:       #7DD3FC;
    --sky-deep:      #0EA5E9;
    --sage:          #A7C4A0;
    --sage-mid:      #6BAE6E;
    --sage-deep:     #3D7A44;
    --surface:       #FFFFFF;
    --border:        #DDD6FE;
    --text-dark:     #1E1B3A;
    --text-mid:      #4B4870;
    --text-muted:    #8B87B0;
    --radius:        14px;
    --shadow:        0 2px 20px rgba(124,58,237,0.09);
}

/* ── Base — solid 3-stop gradient background ── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
    background: linear-gradient(135deg, #EDE9FE 0%, #DBEAFE 50%, #DCFCE7 100%) !important;
    color: var(--text-dark) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    min-height: 100vh;
}

/* Fix Streamlit inner containers to stay transparent */
[data-testid="stAppViewBlockContainer"] {
    background: transparent !important;
}
[data-testid="stVerticalBlock"],
[data-testid="block-container"] {
    background: transparent !important;
}

/* ── Hide chrome ── */
#MainMenu, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }

/* ── Page title ── */
.page-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--text-dark);
    letter-spacing: -0.03em;
    margin: 0.5rem 0 0.2rem;
}
.page-sub {
    font-size: 0.92rem;
    font-weight: 400;
    color: var(--text-muted);
    margin: 0 0 1.6rem;
}

/* ── Divider ── */
.fancy-divider {
    height: 2px;
    background: linear-gradient(90deg, #A78BFA, #7DD3FC, #6BAE6E);
    border-radius: 2px;
    margin: 1.8rem 0;
    opacity: 0.4;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--lavender-deep);
    margin-bottom: 0.25rem;
}
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-dark);
    margin-bottom: 1rem;
}

/* ── File uploader — force light ── */
[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #A78BFA !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] > div {
    background: #FFFFFF !important;
}
[data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    color: var(--text-dark) !important;
}
[data-testid="stFileUploader"] section > div {
    background: #FFFFFF !important;
    color: var(--text-dark) !important;
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: var(--text-mid) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
/* The browse button inside uploader */
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button {
    background: #F3F0FF !important;
    border: 1px solid #A78BFA !important;
    color: var(--lavender-deep) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploader"] label {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

/* ── Number input ── */
[data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-dark) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.95rem !important;
}
[data-testid="stNumberInput"] label {
    color: var(--text-mid) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

/* ── Run Analysis button ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #A78BFA 0%, #0EA5E9 100%) !important;
    color: #FFFFFF !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2.2rem !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 18px rgba(124,58,237,0.25) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(124,58,237,0.38) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DDD6FE !important;
    border-radius: var(--radius) !important;
    padding: 1rem 1.2rem !important;
    box-shadow: var(--shadow) !important;
    position: relative;
    overflow: hidden;
}
[data-testid="stMetric"]::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #A78BFA, #7DD3FC, #6BAE6E);
}
[data-testid="stMetric"] label {
    color: var(--text-muted) !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.09em !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-dark) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.65) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 3px !important;
    border: 1px solid #DDD6FE !important;
    backdrop-filter: blur(8px);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 0.45rem 1.05rem !important;
    transition: all 0.2s !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #A78BFA, #7DD3FC) !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 10px rgba(167,139,250,0.4) !important;
}

/* ── Dataframe — force white background, dark text ── */
[data-testid="stDataFrame"],
[data-testid="stDataFrame"] > div,
[data-testid="stDataFrame"] iframe {
    background: #FFFFFF !important;
    border: 1px solid #DDD6FE !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow) !important;
}
/* Target the inner styledDataGrid via iframe override — Streamlit uses an iframe */
.stDataFrame iframe {
    background: white !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: #FFFFFF !important;
    border: 1px solid #DDD6FE !important;
    border-radius: 8px !important;
    color: var(--text-dark) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
[data-testid="stSelectbox"] label {
    color: var(--text-mid) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

/* ── Download buttons ── */
[data-testid="stDownloadButton"] > button {
    background: #F3F0FF !important;
    border: 1.5px solid #A78BFA !important;
    color: var(--lavender-deep) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    border-radius: 8px !important;
    transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #EDE9FE !important;
    border-color: var(--lavender-deep) !important;
}

/* ── Alerts ── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    background: #F0FDF4 !important;
    border: 1px solid #86EFAC !important;
    color: #166534 !important;
}

/* ── Insight cards ── */
.insight-card {
    background: rgba(255,255,255,0.75);
    border: 1px solid #DDD6FE;
    border-left: 4px solid #A78BFA;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
    color: var(--text-mid);
    font-size: 0.91rem;
    line-height: 1.6;
    backdrop-filter: blur(6px);
}

/* ── Markdown headings ── */
[data-testid="stMarkdown"] h3,
[data-testid="stMarkdown"] h4 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    color: var(--text-dark) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--lavender-deep) !important; }
</style>
""", unsafe_allow_html=True)

# =========================================================
#  PLOTLY THEME — light background, dark visible text
# =========================================================
PALETTE = ["#A78BFA", "#38BDF8", "#4ADE80", "#FB7185", "#FBBF24", "#C084FC"]

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E1B3A", size=12),
    title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E1B3A", size=14, weight=700),
    margin=dict(l=16, r=16, t=48, b=16),
    colorway=PALETTE,
    xaxis=dict(
        showgrid=False, zeroline=False,
        color="#4B4870",
        tickfont=dict(color="#1E1B3A", size=12)
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(196,181,253,0.25)",
        zeroline=False,
        color="#4B4870",
        tickfont=dict(color="#1E1B3A", size=12)
    ),
    legend=dict(
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#DDD6FE",
        font=dict(color="#1E1B3A")
    ),
)

def style_fig(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    # Ensure all axis text is dark and visible
    fig.update_xaxes(tickfont=dict(color="#1E1B3A", size=12), title_font=dict(color="#1E1B3A"))
    fig.update_yaxes(tickfont=dict(color="#1E1B3A", size=12), title_font=dict(color="#1E1B3A"))
    return fig

# =========================================================
#  KNAPSACK OPTIMISATION
# =========================================================
def fast_optimization(df, budget):
    df = df.sort_values(by=["ROI", "Churn_Probability"], ascending=[False, False])
    selected_rows, total_cost, total_profit = [], 0, 0
    for _, row in df.iterrows():
        cost = row["Retention_Cost"]
        if total_cost + cost <= budget:
            selected_rows.append(row)
            total_cost += cost
            total_profit += row["Adjusted_Benefit"]
    return pd.DataFrame(selected_rows), total_cost, total_profit

# =========================================================
#  PAGE TITLE
# =========================================================
st.markdown('<div class="page-title">Customer Churn Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">ML-powered retention analytics · Budget optimisation · Campaign strategy</div>', unsafe_allow_html=True)

# =========================================================
#  CONTROLS
# =========================================================
col_up, col_bud = st.columns([2, 1])
with col_up:
    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
with col_bud:
    budget = st.number_input("Retention Budget (Rs)", value=50000, step=1000)

btn_col, _ = st.columns([1, 4])
with btn_col:
    run_btn = st.button("Run Analysis")

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# =========================================================
#  RUN ANALYSIS
# =========================================================
if run_btn:
    if not uploaded_file:
        st.error("Please upload a CSV file first.")
        st.stop()

    with st.spinner("Running advanced churn analysis..."):
        time.sleep(1)
        df = pd.read_csv(uploaded_file)
        (full_df, at_risk_df, high_df, med_df, low_df,
         discount_df, support_df, contract_df, metrics) = batch_predict(df)

        opt_df = at_risk_df.copy()
        opt_df = opt_df[opt_df["Retention_Cost"] > 0]
        opt_df["Adjusted_Benefit"] = opt_df["Net_Benefit"] * opt_df["Success_Prob"]
        opt_df["ROI"] = opt_df["Adjusted_Benefit"] / opt_df["Retention_Cost"]
        opt_df = opt_df.sort_values(by="ROI", ascending=False).head(1000)
        opt_df["Retention_Cost"] = opt_df["Retention_Cost"].astype(int)

        selected_df, total_cost, total_profit = fast_optimization(opt_df, int(budget))
        remaining_budget = int(budget) - selected_df["Retention_Cost"].sum()
        if remaining_budget > 0:
            leftover_df = opt_df.drop(selected_df.index)
            for _, row in leftover_df.iterrows():
                if row["Retention_Cost"] <= remaining_budget:
                    selected_df = pd.concat([selected_df, row.to_frame().T])
                    remaining_budget -= row["Retention_Cost"]

        total_cost   = selected_df["Retention_Cost"].sum()
        total_profit = selected_df["Adjusted_Benefit"].sum()

        selected_df["ROI"] = selected_df["Adjusted_Benefit"] / selected_df["Retention_Cost"]
        selected_df["Selection_Reason"] = selected_df["ROI"].apply(
            lambda r: "High ROI & High Success Probability" if r > 3
                      else "Moderate ROI" if r > 1
                      else "Low Cost Opportunity"
        )

        st.session_state.update({
            "full": full_df, "high": high_df, "med": med_df, "low": low_df,
            "risk": at_risk_df, "discount": discount_df, "support": support_df,
            "contract": contract_df, "opt": selected_df,
            "profit": total_profit, "cost": total_cost,
            "budget": budget, "metrics": metrics
        })

# =========================================================
#  INSIGHTS GENERATOR
# =========================================================
def generate_business_insights(full_df, at_risk_df, high_df, discount_df,
                                support_df, contract_df, opt_df, budget, used, profit):
    insights = []
    at_risk_pct = (len(at_risk_df) / len(full_df)) * 100
    insights.append(f"{at_risk_pct:.1f}% of customers are at risk of churn, indicating a significant retention opportunity.")
    if len(high_df) > 0:
        high_loss = high_df["Expected_Loss"].sum()
        insights.append(f"High-risk customers alone account for a potential loss of Rs {high_loss:,.0f}, making them the top priority segment.")
    campaign_data = {
        "Discount": discount_df["Net_Benefit"].sum(),
        "Support":  support_df["Net_Benefit"].sum(),
        "Contract": contract_df["Net_Benefit"].sum()
    }
    best_campaign = max(campaign_data, key=campaign_data.get)
    insights.append(f"The {best_campaign} campaign delivers the highest return, making it the most effective retention strategy.")
    if len(opt_df) > 0:
        coverage = (len(opt_df) / len(at_risk_df)) * 100 if len(at_risk_df) > 0 else 0
        insights.append(f"Targeting only {len(opt_df)} customers (~{coverage:.1f}% of at-risk users) captures a large portion of the total profit.")
    utilization = (used / budget) * 100 if budget > 0 else 0
    if utilization < 60:
        insights.append("A significant portion of the budget remains unused, indicating diminishing returns beyond selected customers.")
    else:
        insights.append("Budget is efficiently utilized to maximize returns from high-value customers.")
    insights.append(f"Overall, the strategy is expected to generate Rs {profit:,.0f} in profit through targeted retention efforts.")
    return insights

# =========================================================
#  TABS
# =========================================================
if "full" in st.session_state:

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Full Results",
        "Segmentation",
        "Campaigns",
        "Optimisation",
        "Summary",
    ])

    # ── TAB 1: Full Results ──
    with tab1:
        df = st.session_state["full"]
        st.markdown('<div class="section-label">Complete dataset</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">All Customer Records</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, height=480)
        st.download_button(
            "Download Full Results",
            df.to_csv(index=False),
            "full_results.csv",
            mime="text/csv"
        )

    # ── TAB 2: Segmentation ──
    with tab2:
        st.markdown('<div class="section-label">Risk tiers</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Customer Segments</div>', unsafe_allow_html=True)

        option = st.selectbox("Select segment", ["High", "Medium", "Low", "At Risk"])
        data_map = {
            "High":    st.session_state["high"],
            "Medium":  st.session_state["med"],
            "Low":     st.session_state["low"],
            "At Risk": st.session_state["risk"]
        }
        seg_df = data_map[option]
        st.metric(f"{option} Risk Customers", len(seg_df))
        st.dataframe(seg_df, use_container_width=True, height=440)
        st.download_button(
            f"Download {option} Risk Segment",
            seg_df.to_csv(index=False),
            f"segment_{option.lower().replace(' ', '_')}.csv",
            mime="text/csv"
        )

    # ── TAB 3: Campaigns ──
    with tab3:
        st.markdown('<div class="section-label">Intervention strategies</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Campaign Analysis</div>', unsafe_allow_html=True)

        option = st.selectbox("Select campaign", ["Discount", "Support", "Contract"])
        cmap = {
            "Discount": st.session_state["discount"],
            "Support":  st.session_state["support"],
            "Contract": st.session_state["contract"]
        }
        camp_df = cmap[option]
        st.metric("Customers in Campaign", len(camp_df))
        st.dataframe(camp_df, use_container_width=True, height=440)
        st.download_button(
            f"Download {option} Campaign",
            camp_df.to_csv(index=False),
            f"campaign_{option.lower()}.csv",
            mime="text/csv"
        )

    # ── TAB 4: Optimisation ──
    with tab4:
        df = st.session_state["opt"]
        st.markdown('<div class="section-label">Knapsack solver</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Budget Optimisation Result</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Customers Targeted", len(df))
        c2.metric("Total Cost",         f"Rs {st.session_state['cost']:,.0f}")
        c3.metric("Expected Profit",    f"Rs {st.session_state['profit']:,.0f}")
        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, height=440)
        st.download_button(
            "Download Optimisation Results",
            df.to_csv(index=False),
            "optimisation_results.csv",
            mime="text/csv"
        )

    # ── TAB 5: Summary ──
    with tab5:
        full_df     = st.session_state["full"]
        high_df     = st.session_state["high"]
        med_df      = st.session_state["med"]
        low_df      = st.session_state["low"]
        at_risk_df  = st.session_state["risk"]
        discount_df = st.session_state["discount"]
        support_df  = st.session_state["support"]
        contract_df = st.session_state["contract"]
        opt_df      = st.session_state["opt"]
        budget      = st.session_state["budget"]
        used        = st.session_state["cost"]
        profit      = st.session_state["profit"]

        insights = generate_business_insights(
            full_df, at_risk_df, high_df, discount_df,
            support_df, contract_df, opt_df, budget, used, profit
        )

        # KPIs
        st.markdown('<div class="section-label">At a glance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Key Performance Metrics</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", len(full_df))
        c2.metric("At Risk",         len(at_risk_df))
        c3.metric("Expected Profit", f"Rs {profit:,.0f}")
        c4.metric("Budget Utilized", f"{(used / budget) * 100:.1f}%")

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

        # Charts row 1
        st.markdown('<div class="section-label">Customer and financial overview</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            risk_plot_df = pd.DataFrame({
                "Risk":  ["High", "Medium", "Low"],
                "Count": [len(high_df), len(med_df), len(low_df)]
            })
            fig1 = px.pie(
                risk_plot_df, names="Risk", values="Count",
                title="Risk Distribution",
                color="Risk",
                color_discrete_map={"High": "#FB7185", "Medium": "#FBBF24", "Low": "#4ADE80"},
                hole=0.42
            )
            fig1.update_traces(
                textfont=dict(color="#1E1B3A", size=13),
                marker_line_color="white",
                marker_line_width=2
            )
            style_fig(fig1)
            fig1.update_layout(
                legend=dict(font=dict(color="#1E1B3A", size=12))
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            finance_df = pd.DataFrame({
                "Metric": ["Retention Cost", "Expected Loss", "Net Benefit"],
                "Value":  [
                    full_df["Retention_Cost"].sum(),
                    full_df["Expected_Loss"].sum(),
                    full_df["Net_Benefit"].sum()
                ]
            })
            fig2 = px.bar(
                finance_df, x="Metric", y="Value",
                title="Financial Overview",
                color="Metric",
                color_discrete_sequence=["#A78BFA", "#FB7185", "#4ADE80"]
            )
            fig2.update_traces(marker_line_width=0, width=0.5)
            style_fig(fig2)
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

        # Campaign performance
        st.markdown('<div class="section-label">Intervention analysis</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Campaign Performance</div>', unsafe_allow_html=True)

        campaign_df = pd.DataFrame([
            {"Campaign": "Discount", "Customers": len(discount_df), "Benefit (Rs)": discount_df["Net_Benefit"].sum()},
            {"Campaign": "Support",  "Customers": len(support_df),  "Benefit (Rs)": support_df["Net_Benefit"].sum()},
            {"Campaign": "Contract", "Customers": len(contract_df), "Benefit (Rs)": contract_df["Net_Benefit"].sum()},
        ])

        col1, col2 = st.columns([1, 2])
        with col1:
            st.dataframe(campaign_df, use_container_width=True)
            st.download_button(
                "Download Campaign Summary",
                campaign_df.to_csv(index=False),
                "campaign_summary.csv",
                mime="text/csv"
            )
        with col2:
            fig3 = px.bar(
                campaign_df, x="Campaign", y="Benefit (Rs)",
                title="Campaign Profit Comparison",
                color="Campaign",
                color_discrete_sequence=["#A78BFA", "#38BDF8", "#4ADE80"]
            )
            fig3.update_traces(marker_line_width=0, width=0.5)
            style_fig(fig3)
            fig3.update_layout(showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

        best_camp = campaign_df.loc[campaign_df["Benefit (Rs)"].idxmax()]
        st.success(f"Best Campaign: {best_camp['Campaign']} with Rs {best_camp['Benefit (Rs)']:,.2f} in net benefit")

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

        # Budget
        st.markdown('<div class="section-label">Budget allocation</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Budget Optimisation</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Budget", f"Rs {budget:,.0f}")
            st.metric("Budget Used",  f"Rs {used:,.0f}")
            st.metric("Remaining",    f"Rs {(budget - used):,.0f}")
        with col2:
            budget_chart = pd.DataFrame({
                "Category": ["Used", "Remaining"],
                "Amount":   [used, budget - used]
            })
            fig4 = go.Figure(go.Bar(
                x=budget_chart["Category"],
                y=budget_chart["Amount"],
                marker_color=["#A78BFA", "#4ADE80"],
                marker_line_width=0,
                width=0.5
            ))
            fig4.update_layout(title="Budget Utilization", **PLOTLY_LAYOUT)
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

        # Insights
        st.markdown('<div class="section-label">Recommendations</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Key Business Insights</div>', unsafe_allow_html=True)
        for insight in insights:
            st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)

    