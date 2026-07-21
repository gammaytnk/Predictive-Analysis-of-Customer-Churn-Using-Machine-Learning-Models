class CostBenefitAnalyzer:

    def calculate(self, churn_prob, input_data, action):
        monthly = input_data['MonthlyCharges']

        # --- EXPECTED FUTURE LIFETIME ---
        expected_lifetime = 12 * (1 - churn_prob)

        # --- CUSTOMER VALUE (FUTURE CLV APPROX) ---
        customer_value = monthly * expected_lifetime

        # --- DYNAMIC RETENTION COST BASED ON ACTION ---
        action_lower = action.lower()

        if "discount" in action_lower:
            retention_cost = 0.2 * monthly * 3

        elif "support" in action_lower:
            retention_cost = 0.1 * monthly * 2

        elif "contract" in action_lower:
            retention_cost = 0.15 * monthly * 6

        else:
            retention_cost = 0.1 * monthly * 3  # fallback

        # --- EXPECTED LOSS ---
        expected_loss = churn_prob * customer_value

        # --- NET BENEFIT ---
        net_benefit = expected_loss - retention_cost

        if net_benefit > 0:
            decision = "Retain Customer"
        else:
            decision = "Not Cost Effective"

        return {
            "Retention_Cost": round(retention_cost, 2),
            "Customer_Value": round(customer_value, 2),
            "Expected_Loss": round(expected_loss, 2),
            "Net_Benefit": round(net_benefit, 2),
            "Decision": decision
        }