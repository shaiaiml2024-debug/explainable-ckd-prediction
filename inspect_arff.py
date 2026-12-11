
import csv
import re

files = [
    "dataset/chronic+kidney+disease/Chronic_Kidney_Disease/chronic_kidney_disease.arff",
    "dataset/chronic+kidney+disease/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff"
]

for file_path in files:
    print("\n==========", file_path, "==========")

    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    columns = [
        line for line in lines
        if re.match(r"\s*@attribute\b", line, re.IGNORECASE)
    ]

    data_start = next(
        i for i, line in enumerate(lines)
        if line.strip().lower().startswith("@data")
    )

    rows = []
    malformed = []

    for line_number, line in enumerate(lines[data_start + 1:], start=data_start + 2):
        if not line.strip() or line.strip().startswith("%"):
            continue

        row = next(csv.reader([line.strip()]))

        if len(row) > len(columns):
            malformed.append((line_number, len(row), line.strip()))

        rows.append(row)

    print("Columns:", len(columns))
    print("Data rows:", len(rows))
    print("Malformed rows:", len(malformed))

    for item in malformed:
        print("Problem row:", item)
