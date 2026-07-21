class WhatIfSimulator:

    def simulate(self, churn_prob, input_data, action):
        monthly = input_data['MonthlyCharges']
        tenure = input_data['tenure']

        # --- EFFECT OF ACTIONS (ASSUMPTIONS) ---
        # These are realistic approximations

        if "discount" in action.lower():
            new_prob = churn_prob * 0.75   # 25% reduction

        elif "contract" in action.lower():
            new_prob = churn_prob * 0.80   # 20% reduction

        elif "support" in action.lower():
            new_prob = churn_prob * 0.85   # 15% reduction

        else:
            new_prob = churn_prob * 0.90   # general improvement

        # --- RECALCULATE FINANCIALS ---
        customer_value = monthly * max(tenure, 1)

        old_loss = churn_prob * customer_value
        new_loss = new_prob * customer_value

        improvement = old_loss - new_loss

        return {
            "New_Churn_Probability": round(new_prob, 4),
            "Revenue_Saved": round(improvement, 2)
        }