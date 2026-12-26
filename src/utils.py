# Purpose: Store reusable helper functions.
# Avoid repeating common operations across project files.
# Keep general utilities separate from model logic.

import csv
from pathlib import Path
import math


def load_csv(file_path):
    """Load CSV records and return them as dictionaries."""
    with open(file_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


DATA_COLUMNS = ["sqft_living", "price", "bedrooms", "bathrooms"]


def is_valid_number(value):
    """Check whether a value can be converted to a finite number."""
    if value is None or value.strip() == "":
        return False

    try:
        number = float(value)
        return math.isfinite(number)
    except ValueError:
        return False


def save_csv(data, file_path, fieldnames):
    """Save a list of dictionaries into a CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
