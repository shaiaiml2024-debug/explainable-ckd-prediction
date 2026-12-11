
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# 1. Load dataset
df = pd.read_csv("dataset/kidney_disease.csv")

# 2. Clean column names and text values
df.columns = df.columns.str.strip()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip().str.lower()

# 3. Separate input features and target
X = df.drop("class", axis=1)

y = df["class"].map({
    "ckd": 1,
    "notckd": 0
})

if y.isna().any():
    raise ValueError("Unexpected target labels found!")

# 4. Identify numerical and categorical columns
numerical_cols = X.select_dtypes(include=np.number).columns.tolist()
categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

print("Numerical columns:", len(numerical_cols))
print("Categorical columns:", len(categorical_cols))

# 5. Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# 6. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# 7. Combine preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# 8. Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 9. Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 10. Create output folder
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 11. Save processed data and preprocessing pipeline
joblib.dump(preprocessor, "models/preprocessor.pkl")

joblib.dump(X_train_processed, "outputs/X_train.pkl")
joblib.dump(X_test_processed, "outputs/X_test.pkl")
joblib.dump(y_train.to_numpy(), "outputs/y_train.pkl")
joblib.dump(y_test.to_numpy(), "outputs/y_test.pkl")

# Save feature names
feature_names = preprocessor.get_feature_names_out()
joblib.dump(feature_names, "outputs/feature_names.pkl")

# 12. Display results
print("\n========== PREPROCESSING RESULTS ==========")

print("Original dataset:", X.shape)
print("Training data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nRemaining missing values in training:",
      np.isnan(X_train_processed).sum())

print("\nPreprocessing completed successfully!")
