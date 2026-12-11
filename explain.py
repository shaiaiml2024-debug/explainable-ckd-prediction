
import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd
import os

# Load saved model and test data
model = joblib.load("models/best_model.pkl")
X_test = joblib.load("outputs/X_test.pkl")
feature_names = joblib.load("outputs/feature_names.pkl")

# Convert test data into a DataFrame
X_test_df = pd.DataFrame(
    X_test,
    columns=feature_names
)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_test_df)

# Handle binary classification output
if isinstance(shap_values, list):
    values_to_plot = shap_values[1]
elif len(shap_values.shape) == 3:
    values_to_plot = shap_values[:, :, 1]
else:
    values_to_plot = shap_values

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Generate SHAP summary plot
shap.summary_plot(
    values_to_plot,
    X_test_df,
    show=False
)

plt.title("SHAP Feature Importance for CKD Prediction")
plt.tight_layout()

plt.savefig(
    "outputs/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("SHAP analysis completed successfully!")
print("Plot saved in outputs/shap_summary.png")
