
from csv import DictReader
from pathlib import Path

data_to_inspect = ["sqft_living", "price"]


def check_fields(value):
    """
    Checks whether a CSV value can be converted to a number.
    """
    if value is None or value.strip() == "":
        return False

    try:
        float(value)
        return True
    except ValueError:
        return False


def inspect_data(file_path):

    total_records = 0
    invalid_sqft = 0
    invalid_price = 0

    with open(file_path, mode="r", encoding="utf-8") as csvfile:
        reader = DictReader(csvfile)

        for i, row in enumerate(reader):

            total_records += 1

            sqft_valid = check_fields(row.get("sqft_living"))
            price_valid = check_fields(row.get("price"))

            if not sqft_valid:
                invalid_sqft += 1

            if not price_valid:
                invalid_price += 1

            if i < 5:
                print({
                    "sqft_living": row.get("sqft_living"),
                    "price": row.get("price")
                })

    print("\nDATASET INSPECTION")
    print("------------------")
    print(f"Total records: {total_records}")
    print(f"Invalid sqft_living: {invalid_sqft}")
    print(f"Invalid price: {invalid_price}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    file_path = project_root / "data" / "raw" / "kc_house_data.csv"

    inspect_data(file_path)


if __name__ == "__main__":
    main()
