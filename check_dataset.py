
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/kidney_disease.csv")

print("\n========== DATASET INFORMATION ==========")
print("Shape:", df.shape)

print("\n========== COLUMN DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["class"].value_counts(dropna=False))

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

print("\n========== DATASET SUMMARY ==========")
print(df.describe(include="all").T)
