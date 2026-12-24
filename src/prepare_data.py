# Purpose: Clean and prepare the raw dataset.
# Handle missing values and select relevant columns.
# Save the cleaned dataset for later use.

import random
from pathlib import Path

from utils import load_csv, is_valid_number, save_csv, DATA_COLUMNS


def select_random_records(data, num_records):
    """Filter valid records, convert values, and select random records."""

    valid_records = []

    for row in data:
        sqft = row.get("sqft_living")
        price = row.get("price")

        if is_valid_number(sqft) and is_valid_number(price):
            valid_records.append({
                "sqft_living": float(sqft),
                "price": float(price)
            })

    if len(valid_records) < num_records:
        raise ValueError(
            f"Only {len(valid_records)} valid records available."
        )

    return random.sample(valid_records, num_records)


def main():
    project_root = Path(__file__).resolve().parent.parent

    input_path = project_root / "data" / "raw" / "kc_house_data.csv"
    output_path = (
        project_root / "data" / "processed" / "house_prices_100.csv"
    )

    random.seed(42)

    data = load_csv(input_path)
    selected_data = select_random_records(data, 100)

    save_csv(selected_data, output_path, DATA_COLUMNS)

    print(f"Successfully saved {len(selected_data)} records.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
