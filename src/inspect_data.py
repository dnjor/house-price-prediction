# Purpose: Inspect the original dataset.
# Check columns, data types, missing values, and sample rows.
# No data cleaning or model training happens here.

from pathlib import Path
from random import random

from utils import load_csv, is_valid_number


DATA_COLUMNS = ["sqft_living", "price"]


def inspect_data(file_path):
    rows = load_csv(file_path)

    invalid_counts = {
        column: 0 for column in DATA_COLUMNS
    }

    print("FIRST FIVE RECORDS")
    print("------------------")

    for index, row in enumerate(rows):
        for column in DATA_COLUMNS:
            if not is_valid_number(row.get(column)):
                invalid_counts[column] += 1

        if index < 5:
            print({
                column: row.get(column)
                for column in DATA_COLUMNS
            })

    print("\nDATASET INSPECTION")
    print("------------------")
    print(f"Total records: {len(rows)}")

    for column, count in invalid_counts.items():
        print(f"Invalid {column}: {count}")


def main():
    project_root = Path(__file__).resolve().parent.parent

    file_path = (
        project_root / "data" / "raw" / "kc_house_data.csv"
    )

    inspect_data(file_path)
    random.seed(42)


if __name__ == "__main__":
    main()
