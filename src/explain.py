import shap
import pickle
import numpy as np

class ChurnExplainer:
    def __init__(self, model_path):
        # Load full saved object
        with open(model_path, "rb") as f:
            data = pickle.load(f)

        # Extract only the model (IMPORTANT)
        self.model = data['model']

        # Initialize SHAP TreeExplainer
        self.explainer = shap.TreeExplainer(self.model)

    def explain(self, X):
        # Get SHAP values
        shap_values = self.explainer.shap_values(X)

        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]   # For binary classification (churn = 1)
        else:
            shap_vals = shap_values

        explanations = []

        for i in range(len(X)):
            # Pair feature names with SHAP values
            feature_contributions = [
    (col, float(np.mean(val))) 
    for col, val in zip(X.columns, shap_vals[i])
]

            # Sort by importance (absolute value)
            sorted_features = sorted(
                feature_contributions,
                key=lambda x: abs(x[1]),
                reverse=True
            )

            # Take top 3 features
            top_features = sorted_features[:3]

            explanations.append(top_features)

        return explanations