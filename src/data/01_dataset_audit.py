
from pathlib import Path
import json
import pandas as pd

# =====================================================
# PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "data" / "interim"

DATASET_PATH = RAW_DATA_DIR / "phishing_email_dataset.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# DATASET CONFIGURATION
# =====================================================

TEXT_COLUMN = "Email Text"
LABEL_COLUMN = "Email Type"


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)


def get_label_distribution(df):
    distribution = df[LABEL_COLUMN].value_counts(dropna=False)

    results = {}

    for label, count in distribution.items():
        label_name = str(label)
        results[label_name] = {
            "count": int(count),
            "percentage": round(float(count / len(df) * 100), 4)
        }

    return results


# =====================================================
# DATASET AUDIT
# =====================================================

def main():

    print_section("PHISHGUARD AI - DATASET AUDIT")

    # -------------------------------------------------
    # Check dataset existence
    # -------------------------------------------------

    if not DATASET_PATH.exists():
        print("[ERROR] Dataset file was not found!")
        print(f"Expected path: {DATASET_PATH}")
        return

    print(f"Dataset: {DATASET_PATH.name}")

    # -------------------------------------------------
    # Load dataset
    # -------------------------------------------------

    print("\nLoading dataset...")

    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as error:
        print(f"[ERROR] Cannot read dataset: {error}")
        return

    # -------------------------------------------------
    # Basic information
    # -------------------------------------------------

    print_section("1. BASIC DATASET INFORMATION")

    total_rows = len(df)
    total_columns = len(df.columns)

    print(f"Total rows:       {total_rows:,}")
    print(f"Total columns:    {total_columns}")

    print("\nColumn names:")

    for column in df.columns:
        print(f" - {column}")

    # -------------------------------------------------
    # Missing values
    # -------------------------------------------------

    print_section("2. MISSING VALUES")

    missing_values = df.isnull().sum()

    for column, count in missing_values.items():
        percentage = count / total_rows * 100 if total_rows else 0

        print(
            f"{column}: {count:,} "
            f"({percentage:.2f}%)"
        )

    total_missing = int(missing_values.sum())

    print(f"\nTotal missing cells: {total_missing:,}")

    # -------------------------------------------------
    # Check required columns
    # -------------------------------------------------

    print_section("3. REQUIRED COLUMNS CHECK")

    required_columns = [TEXT_COLUMN, LABEL_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print("[ERROR] Required columns are missing:")
        for column in missing_columns:
            print(f" - {column}")

        print("\nPlease check the actual column names.")
        return

    print("[OK] Email text column found.")
    print("[OK] Email label column found.")

    # -------------------------------------------------
    # Empty emails
    # -------------------------------------------------

    print_section("4. EMPTY EMAIL ANALYSIS")

    empty_emails = (
        df[TEXT_COLUMN]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    empty_count = int(empty_emails.sum())

    print(f"Empty emails: {empty_count:,}")
    print(
        f"Percentage: "
        f"{empty_count / total_rows * 100:.4f}%"
        if total_rows else "Percentage: 0%"
    )

    # -------------------------------------------------
    # Duplicate analysis
    # -------------------------------------------------

    print_section("5. DUPLICATE ANALYSIS")

    duplicate_full_rows = int(df.duplicated().sum())

    normalized_text = (
        df[TEXT_COLUMN]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    duplicate_email_text = int(
        normalized_text.duplicated().sum()
    )

    print(f"Duplicate full rows: {duplicate_full_rows:,}")
    print(f"Duplicate email texts: {duplicate_email_text:,}")

    # -------------------------------------------------
    # Label distribution
    # -------------------------------------------------

    print_section("6. LABEL DISTRIBUTION")

    label_distribution = get_label_distribution(df)

    for label, information in label_distribution.items():

        print(
            f"{label}: "
            f"{information['count']:,} "
            f"({information['percentage']:.2f}%)"
        )

    # -------------------------------------------------
    # Email length analysis
    # -------------------------------------------------

    print_section("7. EMAIL LENGTH ANALYSIS")

    email_lengths = (
        df[TEXT_COLUMN]
        .fillna("")
        .astype(str)
        .str.len()
    )

    length_statistics = {
        "minimum": int(email_lengths.min()),
        "maximum": int(email_lengths.max()),
        "mean": round(float(email_lengths.mean()), 2),
        "median": float(email_lengths.median()),
        "standard_deviation": round(
            float(email_lengths.std()), 2
        )
    }

    print(f"Minimum length: {length_statistics['minimum']:,}")
    print(f"Maximum length: {length_statistics['maximum']:,}")
    print(f"Mean length:    {length_statistics['mean']:,.2f}")
    print(f"Median length:  {length_statistics['median']:,.2f}")
    print(
        f"Std deviation:  "
        f"{length_statistics['standard_deviation']:,.2f}"
    )

    # -------------------------------------------------
    # Sample emails
    # -------------------------------------------------

    print_section("8. SAMPLE EMAILS")

    for index, row in df.head(3).iterrows():

        email_text = str(row[TEXT_COLUMN])

        print(f"\nSample {index + 1}")
        print(f"Label: {row[LABEL_COLUMN]}")
        print(f"Text: {email_text[:300]}")

        if len(email_text) > 300:
            print("...")

    # -------------------------------------------------
    # Generate report
    # -------------------------------------------------

    print_section("9. SAVING AUDIT REPORT")

    report = {
        "dataset_name": DATASET_PATH.name,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "columns": list(df.columns),
        "missing_values": {
            str(column): int(count)
            for column, count in missing_values.items()
        },
        "total_missing_cells": total_missing,
        "empty_emails": empty_count,
        "duplicate_full_rows": duplicate_full_rows,
        "duplicate_email_texts": duplicate_email_text,
        "label_distribution": label_distribution,
        "email_length_statistics": length_statistics
    }

    json_path = REPORT_DIR / "dataset_audit_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save label statistics separately
    label_rows = []

    for label, information in label_distribution.items():
        label_rows.append({
            "label": label,
            "count": information["count"],
            "percentage": information["percentage"]
        })

    label_csv_path = REPORT_DIR / "label_distribution.csv"

    pd.DataFrame(label_rows).to_csv(
        label_csv_path,
        index=False
    )

    print(f"[SUCCESS] JSON report: {json_path}")
    print(f"[SUCCESS] Label report: {label_csv_path}")

    print_section("AUDIT COMPLETED")

    print("Dataset inspection completed successfully.")
    print("No original dataset rows were modified or deleted.")


if __name__ == "__main__":
    main()
