# Purpose: Clean and prepare the raw dataset.
# Handle missing values and select relevant features.
# Save the cleaned dataset for Multiple Linear Regression.

import random
from pathlib import Path

from src.utils import load_csv, is_valid_number, save_csv


# Features and target selected for our model
PREPARED_COLUMNS = [
    "sqft_living",
    "bedrooms",
    "bathrooms",
    "price"
]


def select_random_records(data, num_records):
    """Filter valid records, convert values, and select random records."""

    valid_records = []

    for row in data:

        # Retrieve the required values
        sqft = row.get("sqft_living")
        bedrooms = row.get("bedrooms")
        bathrooms = row.get("bathrooms")
        price = row.get("price")

        # Check that all required values are valid
        if all(is_valid_number(value) for value in [
            sqft, bedrooms, bathrooms, price
        ]):

            valid_records.append({
                "sqft_living": float(sqft),
                "bedrooms": float(bedrooms),
                "bathrooms": float(bathrooms),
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

    # Keep the original single-feature dataset untouched
    output_path = (
        project_root / "data" / "processed"
        / "house_prices_100_multi.csv"
    )

    random.seed(42)

    data = load_csv(input_path)

    selected_data = select_random_records(data, 100)

    save_csv(selected_data, output_path, PREPARED_COLUMNS)

    print(f"Successfully saved {len(selected_data)} records.")
    print(f"Selected features: {PREPARED_COLUMNS[:-1]}")
    print(f"Target: {PREPARED_COLUMNS[-1]}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
