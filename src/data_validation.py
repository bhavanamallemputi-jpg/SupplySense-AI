import pandas as pd
import pandera.pandas as pa

from pandera import Column, Check


# Define the expected structure of the processed sales dataset.
sales_schema = pa.DataFrameSchema(
    {
        "date": Column(
            pa.DateTime,
            nullable=False,
            coerce=True
        ),

        "store": Column(
            int,
            Check.greater_than(0),
            nullable=False,
            coerce=True
        ),

        "item": Column(
            int,
            Check.greater_than(0),
            nullable=False,
            coerce=True
        ),

        "sales": Column(
            float,
            Check.greater_than_or_equal_to(0),
            nullable=False,
            coerce=True
        ),

        "year": Column(int, nullable=False, coerce=True),
        "month": Column(int, Check.in_range(1, 12), nullable=False, coerce=True),
        "day": Column(int, Check.in_range(1, 31), nullable=False, coerce=True),
        "day_of_week": Column(int, Check.in_range(0, 6), nullable=False, coerce=True),
        "week_of_year": Column(int, Check.in_range(1, 53), nullable=False, coerce=True),
        "quarter": Column(int, Check.in_range(1, 4), nullable=False, coerce=True),
        "is_weekend": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=False,
    coerce=True
)


def validate_sales_data(data):
    """
    Validate the processed sales dataset.

    Returns the validated DataFrame if all checks pass.
    Raises a Pandera error if validation fails.
    """

    validated_data = sales_schema.validate(data)

    return validated_data


def load_and_validate_data(
    file_path="data/processed/processed_sales.csv"
):
    """
    Load the processed sales dataset and validate it.
    """

    data = pd.read_csv(file_path)

    data["date"] = pd.to_datetime(data["date"])

    validated_data = validate_sales_data(data)

    return validated_data


if __name__ == "__main__":

    try:
        validated_data = load_and_validate_data()

        print("DATA VALIDATION SUCCESSFUL")
        print("--------------------------------")
        print(f"Total records: {len(validated_data)}")
        print(f"Total columns: {len(validated_data.columns)}")
        print("Missing values:")
        print(validated_data.isnull().sum())
        print("--------------------------------")
        print("All validation checks passed.")

    except Exception as error:

        print("DATA VALIDATION FAILED")
        print("--------------------------------")
        print(error)