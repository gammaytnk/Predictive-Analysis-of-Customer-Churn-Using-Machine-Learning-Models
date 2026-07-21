import pandas as pd
from batch_predict import batch_predict

# -------- USER CONFIG --------
mode = "all"
# options: "all", "high", "medium", "low", "at_risk"

budget = 50000  # Budget for optimization

print("Step 1: Loading CSV...")
df = pd.read_csv("/Users/yukta/Downloads/customer-churn-reduceed.csv")

print("Step 2: Running batch prediction...")
(
    full_df,
    at_risk_df,
    high_risk_df,
    medium_risk_df,
    low_risk_df,
    discount_df,
    support_df,
    contract_df
) = batch_predict(df)

print("Step 3: Saving output...")

# -------- SAVE BASE OUTPUTS --------
if mode == "all":
    full_df.to_csv("../outputs/full_output.csv", index=False)
    at_risk_df.to_csv("../outputs/at_risk_customers.csv", index=False)
    high_risk_df.to_csv("../outputs/high_risk_customers.csv", index=False)
    medium_risk_df.to_csv("../outputs/medium_risk_customers.csv", index=False)
    low_risk_df.to_csv("../outputs/low_risk_customers.csv", index=False)

elif mode == "high":
    high_risk_df.to_csv("../outputs/high_risk_customers.csv", index=False)

elif mode == "medium":
    medium_risk_df.to_csv("../outputs/medium_risk_customers.csv", index=False)

elif mode == "low":
    low_risk_df.to_csv("../outputs/low_risk_customers.csv", index=False)

elif mode == "at_risk":
    at_risk_df.to_csv("../outputs/at_risk_customers.csv", index=False)

else:
    print("Invalid mode selected")

# -------- SELECT IMPORTANT COLUMNS FOR CAMPAIGNS --------
selected_cols = [
    "customerID",
    "Churn_Probability",
    "Net_Benefit",
    "Decision",
    "Suggested_Action",
    "Top_Reasons",
    "Customer_Value"
]

# -------- SAVE CAMPAIGN FILES --------
discount_df[selected_cols].to_csv("../outputs/discount_campaign.csv", index=False)
support_df[selected_cols].to_csv("../outputs/support_campaign.csv", index=False)
contract_df[selected_cols].to_csv("../outputs/contract_campaign.csv", index=False)

# -------- SUMMARY OUTPUT --------
print("\n------ SUMMARY REPORT ------")

total_customers = len(full_df)
at_risk_customers = len(at_risk_df)

# Overall distribution
total_high_risk = len(full_df[full_df["Risk_Level"] == "High"])
total_medium_risk = len(full_df[full_df["Risk_Level"] == "Medium"])
total_low_risk = len(full_df[full_df["Risk_Level"] == "Low"])

# At-risk distribution
high_risk = len(high_risk_df)
medium_risk = len(medium_risk_df)
low_risk = len(low_risk_df)

# Financials
total_cost = full_df["Retention_Cost"].sum()
total_loss = full_df["Expected_Loss"].sum()
total_profit = full_df["Net_Benefit"].sum()

print(f"Total Customers: {total_customers}")

print("\nOverall Risk Distribution:")
print(f"High Risk: {total_high_risk}")
print(f"Medium Risk: {total_medium_risk}")
print(f"Low Risk: {total_low_risk}")

print(f"\nAt-Risk Customers (>0.4): {at_risk_customers}")
print(f"High Risk (At-Risk): {high_risk}")
print(f"Medium Risk (At-Risk): {medium_risk}")
print(f"Low Risk (At-Risk): {low_risk}")

print("\nFinancial Summary:")
print(f"Total Retention Cost: ₹{total_cost:,.2f}")
print(f"Total Expected Loss: ₹{total_loss:,.2f}")
print(f"Total Net Benefit: ₹{total_profit:,.2f}")

# -------- CAMPAIGN SUMMARY --------
print("\n------ CAMPAIGN REPORT ------")

def campaign_stats(df, name):
    if len(df) == 0:
        print(f"\n{name}: No customers")
        return {
            "name": name,
            "customers": 0,
            "cost": 0,
            "benefit": 0
        }

    total_customers = len(df)
    total_cost = df["Retention_Cost"].sum()
    total_benefit = df["Net_Benefit"].sum()

    print(f"\n{name}:")
    print(f"Customers: {total_customers}")
    print(f"Total Cost: ₹{total_cost:,.2f}")
    print(f"Total Net Benefit: ₹{total_benefit:,.2f}")

    return {
        "name": name,
        "customers": total_customers,
        "cost": total_cost,
        "benefit": total_benefit
    }


discount_stats = campaign_stats(discount_df, "Discount Campaign")
support_stats = campaign_stats(support_df, "Support Campaign")
contract_stats = campaign_stats(contract_df, "Contract Campaign")

campaigns = [discount_stats, support_stats, contract_stats]
campaigns = [c for c in campaigns if c["customers"] > 0]

if campaigns:
    best_campaign = max(campaigns, key=lambda x: x["benefit"])
    print("\nBest Campaign Strategy:")
    print(f"{best_campaign['name']} with Net Benefit ₹{best_campaign['benefit']:,.2f}")
else:
    print("\nNo campaigns available")

# -------- BUDGET OPTIMIZATION --------
print("\n------ OPTIMIZED CUSTOMER SELECTION ------")

optimized_df = at_risk_df.copy()
optimized_df = optimized_df[optimized_df["Retention_Cost"] > 0]

optimized_df["Priority"] = optimized_df["Net_Benefit"] / optimized_df["Retention_Cost"]
optimized_df = optimized_df.sort_values(by="Priority", ascending=False)

selected_rows = []
total_cost = 0
total_profit = 0

for _, row in optimized_df.iterrows():
    cost = row["Retention_Cost"]

    if total_cost + cost <= budget:
        selected_rows.append(row)
        total_cost += cost
        total_profit += row["Net_Benefit"]
    else:
        break

selected_df = pd.DataFrame(selected_rows)

print(f"Budget: ₹{budget:,.2f}")
print(f"Customers Selected: {len(selected_df)}")
print(f"Total Cost Used: ₹{total_cost:,.2f}")
print(f"Total Net Benefit: ₹{total_profit:,.2f}")
print(f"Remaining Budget: ₹{(budget - total_cost):,.2f}")

# -------- SAVE OPTIMIZED CUSTOMERS --------
opt_cols = [
    "customerID",
    "Churn_Probability",
    "Retention_Cost",
    "Net_Benefit",
    "Decision",
    "Suggested_Action",
    "Top_Reasons",
    "Customer_Value"
]

selected_df[opt_cols].to_csv("../outputs/optimized_customers.csv", index=False)

print("\nStep 4: Done!")