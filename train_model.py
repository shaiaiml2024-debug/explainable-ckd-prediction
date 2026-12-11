
import os
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Load processed data
X_train = joblib.load("outputs/X_train.pkl")
X_test = joblib.load("outputs/X_test.pkl")
y_train = joblib.load("outputs/y_train.pkl")
y_test = joblib.load("outputs/y_test.pkl")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and evaluate
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    trained_models[name] = model

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Non-CKD", "CKD"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Display comparison
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select best model by F1 score
best_name = results_df.sort_values(
    by="F1 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_name]

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(trained_models, "models/all_models.pkl")

results_df.to_csv("outputs/model_comparison.csv", index=False)

print("\nBest model by F1 Score:", best_name)
print("Models saved successfully!")
