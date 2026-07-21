class RetentionStrategy:

    def suggest(self, churn_prob, input_data, explanations):
        monthly = input_data['MonthlyCharges']
        tenure = input_data['tenure']
        contract = input_data['Contract']

        # Extract top features influencing churn
        top_features = [feature for feature, _ in explanations]

        # High risk customers
        if churn_prob > 0.75:

            if 'MonthlyCharges' in top_features:
                return "Customer is price-sensitive → Offer discount or cheaper plan"

            elif 'Contract' in top_features:
                return "Encourage long-term contract with incentives"

            elif 'tenure' in top_features:
                return "Improve early engagement and onboarding experience"

            elif 'TechSupport' in top_features:
                return "Provide dedicated tech support assistance"

            else:
                return "Assign customer success team for personalized retention"

        # Medium risk
        elif churn_prob > 0.4:
            return "Send personalized offers and engagement emails"

        # Low risk
        else:
            return "No immediate action required"