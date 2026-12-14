"""Create a beginner-friendly report for the NeoStark used-car dataset."""

import argparse
from pathlib import Path

import pandas as pd


COLUMN_DESCRIPTIONS = {
    "car_id": "Unique identifier assigned to a car record.",
    "brand": "The car manufacturer or make.",
    "model": "The model name of the car.",
    "manufacturing_year": "The year the car was manufactured.",
    "kilometers_driven": "The distance the car has been driven, in kilometers.",
    "fuel_type": "The type of fuel the car uses, such as petrol, diesel, or CNG.",
    "transmission": "Whether the car has a manual or automatic transmission.",
    "owner_type": "The previous ownership category for the car.",
    "seller_type": "Whether the car is being sold by an individual or dealer.",
    "city": "The city where the car is located.",
    "mileage_kmpl": "The car's fuel efficiency, measured in kilometers per liter.",
    "engine_cc": "The engine capacity, measured in cubic centimeters (cc).",
    "max_power_bhp": "The car's maximum engine power, measured in brake horsepower (bhp).",
    "seats": "The number of seats in the car.",
    "selling_price_inr": "The resale price in Indian rupees; this is the target to predict later.",
}


def build_report(dataset_path: Path) -> str:
    """Load the original CSV and return a report based only on its contents."""
    df = pd.read_csv(dataset_path)

    missing_columns = [column for column in df.columns if column not in COLUMN_DESCRIPTIONS]
    if missing_columns:
        raise ValueError(f"No beginner-friendly description is defined for: {missing_columns}")

    duplicate_id_mask = df["car_id"].duplicated(keep=False)
    duplicate_rows = int(df.duplicated().sum())
    numeric_columns = df.select_dtypes(include="number").columns
    categorical_columns = df.select_dtypes(exclude="number").columns

    lines = [
        "NEOSTARK USED-CAR DATASET SUMMARY REPORT",
        "=" * 42,
        f"Source file: {dataset_path.resolve()}",
        "Analysis method: Python and Pandas; source data was read only and not modified.",
        "",
        "1. DATASET SIZE",
        "-" * 16,
        f"Rows: {df.shape[0]:,}",
        f"Columns: {df.shape[1]:,}",
        "",
        "2. FIRST 10 RECORDS",
        "-" * 21,
        df.head(10).to_string(index=False),
        "",
        "3. COLUMN NAMES AND DATA TYPES",
        "-" * 31,
        df.dtypes.rename("Data type").to_string(),
        "",
        "4. COLUMN DESCRIPTIONS (SIMPLE ENGLISH)",
        "-" * 40,
    ]

    for column in df.columns:
        lines.append(f"{column}: {COLUMN_DESCRIPTIONS[column]}")

    lines.extend(
        [
            "",
            "5. MISSING VALUES",
            "-" * 18,
            "Missing values by column (count and percentage):",
            "",
            df.isna()
            .sum()
            .rename("Missing count")
            .to_frame()
            .assign(
                **{
                    "Missing percent": (
                        df.isna().sum().div(len(df)).mul(100).round(2)
                    )
                }
            )
            .to_string(),
            "",
            f"Total missing cells: {int(df.isna().sum().sum()):,}",
            "",
            "6. DUPLICATE RECORDS",
            "-" * 22,
            (
                "Exact duplicate rows (all columns identical, counting repeats "
                f"after the first): {duplicate_rows:,}"
            ),
            (
                "Duplicate car_id values (repeated occurrences after the first): "
                f"{int(df['car_id'].duplicated().sum()):,}"
            ),
            (
                "Distinct car_id values that occur more than once: "
                f"{int(df.loc[duplicate_id_mask, 'car_id'].nunique()):,}"
            ),
            (
                "Rows carrying a car_id that occurs more than once: "
                f"{int(duplicate_id_mask.sum()):,}"
            ),
            "",
            "7. BASIC STATISTICAL INFORMATION",
            "-" * 34,
            "Numeric columns:",
            "",
            df[numeric_columns].describe().to_string(),
            "",
            "Text/category columns:",
            "",
            df[categorical_columns].describe().to_string(),
            "",
            "8. TARGET VARIABLE",
            "-" * 20,
            "Target variable: selling_price_inr",
            (
                "Meaning: the car's resale price in Indian rupees. It is the value "
                "a future model could be asked to predict; no model was trained."
            ),
            "",
            "9. QUICK DATA-QUALITY NOTES",
            "-" * 28,
            (
                "The minimum kilometers_driven value is "
                f"{df['kilometers_driven'].min():,.0f}; negative distance values "
                "may need checking before later analysis."
            ),
            (
                "The maximum manufacturing_year value is "
                f"{df['manufacturing_year'].max():,.0f}; confirm unusual years "
                "against the dataset's source before later analysis."
            ),
            "These notes flag values for review; this report does not change or remove data.",
            "",
            "10. SUMMARY",
            "-" * 13,
            (
                f"This dataset contains {df.shape[0]:,} car records and "
                f"{df.shape[1]} columns. It describes vehicle details, location, "
                "and resale price. Check the missing values, repeated identifiers, "
                "and unusual values before using it in a later task."
            ),
            "",
            "End of report.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize the NeoStark used-car CSV without modifying it."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path.home() / "Downloads" / "used_car_price_dataset.csv",
        help="Path to the source CSV (defaults to ~/Downloads/used_car_price_dataset.csv).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("dataset_report.txt"),
        help="Path for the generated report (defaults to dataset_report.txt next to this script).",
    )
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"Dataset file does not exist: {args.dataset}")
    if args.dataset.resolve() == args.output.resolve():
        parser.error("The report output path must not overwrite the source dataset.")

    report = build_report(args.dataset)
    args.output.write_text(report, encoding="utf-8")
    print(f"Report saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
