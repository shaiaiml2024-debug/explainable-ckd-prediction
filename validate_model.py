
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# 1. Load original dataset
DATA_PATH = "dataset/kidney_disease.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Dataset not found: " + DATA_PATH)

df = pd.read_csv(DATA_PATH)

# 2. Clean column names
df.columns = df.columns.str.strip().str.lower()

# 3. Clean text columns using ordinary Python strings
text_columns = [
    "rbc", "pc", "pcc", "ba", "htn",
    "dm", "cad", "appet", "pe", "ane", "class"
]

for col in text_columns:
    df[col] = df[col].apply(
        lambda value: str(value).strip().lower()
        if pd.notna(value) else np.nan
    )

# Replace question marks with missing values
df = df.replace(r"^\?$", np.nan, regex=True)

# 4. Separate features and target
y = df["class"].map({
    "ckd": 1,
    "notckd": 0
})

if y.isna().any():
    raise ValueError("Unexpected or missing target labels found.")

X = df.drop(columns=["class"])

numerical_features = [
    "age", "bp", "sg", "al", "su", "bgr", "bu",
    "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"
]

categorical_features = [
    "rbc", "pc", "pcc", "ba", "htn",
    "dm", "cad", "appet", "pe", "ane"
]

expected_columns = numerical_features + categorical_features

missing_columns = [
    col for col in expected_columns if col not in X.columns
]

if missing_columns:
    raise ValueError("Missing columns: " + str(missing_columns))

X = X[expected_columns].copy()

# 5. Convert numerical columns
for col in numerical_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Ensure categorical columns use ordinary object dtype
for col in categorical_features:
    X[col] = X[col].astype(object)

# 6. Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 7. Machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=10000,
        solver="lbfgs"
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

# 8. Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

results = []

print("\nCKD MODEL VALIDATION")
print("=" * 55)
print("Dataset records:", len(X))
print("CKD records:", int(y.sum()))
print("Non-CKD records:", int((y == 0).sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

print("\nRunning 5-fold cross-validation...\n")

for name, classifier in models.items():

    full_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])

    scores = cross_validate(
        full_pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    row = {"Model": name}

    print(name)

    for metric in scoring:
        values = scores["test_" + metric]

        mean_score = values.mean()
        std_score = values.std()

        row[metric.capitalize() + " Mean"] = mean_score
        row[metric.capitalize() + " Std"] = std_score

        print(
            f"{metric}: {mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

    results.append(row)
    print("-" * 45)

# 9. Save results
results_df = pd.DataFrame(results)

os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/cross_validation_results.csv",
    index=False
)

print("\nValidation completed successfully!")
print("Results saved to outputs/cross_validation_results.csv")

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))
