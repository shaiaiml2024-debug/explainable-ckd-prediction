import csv
import re
import pandas as pd

file_path = "dataset/chronic+kidney+disease/Chronic_Kidney_Disease/chronic_kidney_disease.arff"

with open(file_path, "r", encoding="utf-8") as file:
    lines = file.readlines()

columns = []

for line in lines:
    if line.strip().lower().startswith("@data"):
        break

    match = re.match(
        r"\s*@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))",
        line,
        re.IGNORECASE
    )

    if match:
        columns.append(next(x for x in match.groups() if x))

data_start = next(
    i for i, line in enumerate(lines)
    if line.strip().lower().startswith("@data")
)

rows = []

for line_number, line in enumerate(lines[data_start + 1:], start=data_start + 2):

    if not line.strip() or line.strip().startswith("%"):
        continue

    row = next(csv.reader([line.strip()]))

    # Remove extra trailing empty values
    while len(row) > len(columns) and row[-1].strip() == "":
        row.pop()

    # Correct the known extra value in the final record
    if (
        len(row) == 26
        and row[21].strip().lower() == "no"
        and row[22].strip().lower() == "good"
        and row[25].strip().lower() == "notckd"
    ):
        del row[21]

    if len(row) != len(columns):
        raise ValueError(
            f"Unexpected values at line {line_number}: {len(row)}"
        )

    rows.append([value.strip() for value in row])

df = pd.DataFrame(rows, columns=columns)

df.replace(["?", ""], pd.NA, inplace=True)

df.to_csv("dataset/kidney_disease.csv", index=False)

print("\nDataset converted successfully!")
print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["class"].value_counts())

print("\nLast record:")
print(df.iloc[-1].to_string())

