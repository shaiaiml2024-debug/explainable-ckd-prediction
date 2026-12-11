
import os
import pandas as pd
import numpy as np

DATA_PATH = "dataset/kidney_disease.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Original dataset not found.")

df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Clean text values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].apply(
        lambda x: str(x).strip().lower()
        if pd.notna(x) else np.nan
    )

df = df.replace(r"^\?$", np.nan, regex=True)

print("\n" + "=" * 60)
print("CHRONIC KIDNEY DISEASE DATASET RELIABILITY AUDIT")
print("=" * 60)

# 1. Dataset size
print("\n1. DATASET SIZE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Target distribution
print("\n2. TARGET DISTRIBUTION")
print(df["class"].value_counts(dropna=False))

# 3. Missing values
print("\n3. MISSING VALUES")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    print(missing)
else:
    print("No missing values found.")

# 4. Duplicate records
print("\n4. DUPLICATE RECORDS")
print("Complete duplicate rows:", df.duplicated().sum())

feature_columns = [c for c in df.columns if c != "class"]

print(
    "Duplicate feature rows:",
    df.duplicated(subset=feature_columns).sum()
)

# 5. Conflicting labels for identical features
print("\n5. CONFLICTING LABEL CHECK")

duplicate_features = df[
    df.duplicated(subset=feature_columns, keep=False)
]

if duplicate_features.empty:
    print("No repeated feature combinations found.")
else:
    label_counts = (
        duplicate_features.groupby(feature_columns, dropna=False)["class"]
        .nunique(dropna=False)
    )

    conflicts = label_counts[label_counts > 1]

    print("Repeated feature combinations:", len(label_counts))
    print("Combinations with conflicting labels:", len(conflicts))

# 6. Column information
print("\n6. FEATURE INFORMATION")

for col in df.columns:
    print(
        f"{col}: "
        f"type={df[col].dtype}, "
        f"unique_values={df[col].nunique(dropna=True)}, "
        f"missing={df[col].isna().sum()}"
    )

# 7. Check target labels
print("\n7. TARGET LABEL CHECK")
print("Unique target labels:", df["class"].dropna().unique())

unexpected = set(df["class"].dropna().unique()) - {"ckd", "notckd"}

if unexpected:
    print("Unexpected labels:", unexpected)
else:
    print("Target labels are consistent.")

# 8. Check original row ordering
print("\n8. ORIGINAL ROW ORDER CHECK")

mapped_class = df["class"].map({"ckd": 1, "notckd": 0})

print(
    "Target-class changes between adjacent rows:",
    int((mapped_class != mapped_class.shift()).sum() - 1)
)

print(
    "First 10 target labels:",
    df["class"].head(10).tolist()
)

print(
    "Last 10 target labels:",
    df["class"].tail(10).tolist()
)

# 9. Check possible identifier-like columns
print("\n9. POSSIBLE IDENTIFIER CHECK")

identifier_words = ["id", "index", "serial", "number"]

possible_ids = [
    col for col in df.columns
    if any(word in col for word in identifier_words)
]

if possible_ids:
    print("Review these columns:", possible_ids)
else:
    print("No obvious identifier columns found.")

# 10. Save audit summary
os.makedirs("outputs", exist_ok=True)

summary = pd.DataFrame({
    "Column": df.columns,
    "Data Type": [str(df[c].dtype) for c in df.columns],
    "Unique Values": [df[c].nunique(dropna=True) for c in df.columns],
    "Missing Values": [df[c].isna().sum() for c in df.columns]
})

summary.to_csv("outputs/dataset_audit_summary.csv", index=False)

print("\n" + "=" * 60)
print("DATASET AUDIT COMPLETED")
print("Summary saved to outputs/dataset_audit_summary.csv")
print("=" * 60)
