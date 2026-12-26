# Purpose: Explore and understand the dataset.
# Analyze distributions, statistics, and feature relationships.
# Identify patterns that may affect the model.

from pathlib import Path

from utils import load_csv, DATA_COLUMNS


def calculate_statistics(values):
    """Calculate average, minimum, and maximum."""

    if not values:
        raise ValueError("Cannot calculate statistics on empty data.")

    average = sum(values) / len(values)
    minimum = min(values)
    maximum = max(values)

    return {
        "average": average,
        "minimum": minimum,
        "maximum": maximum
    }


def main():
    project_root = Path(__file__).resolve().parent.parent

    file_path = (
        project_root / "data" / "processed" / "house_prices_100_multi.csv"
    )

    data = load_csv(file_path)

    for column in DATA_COLUMNS:
        values = [float(row[column]) for row in data]

        statistics = calculate_statistics(values)

        print(f"\n{column.upper()}")
        print("------------------")
        print(f"Average: {statistics['average']:.2f}")
        print(f"Minimum: {statistics['minimum']:.2f}")
        print(f"Maximum: {statistics['maximum']:.2f}")


if __name__ == "__main__":
    main()
