
from pathlib import Path
import pandas as pd
import json

# =====================================================
# PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/raw/phishing_email_dataset.csv"
OUTPUT_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "data/interim"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "phishing_emails_clean.csv"
LONG_EMAILS_PATH = REPORT_DIR / "long_emails_review.csv"
REPORT_PATH = REPORT_DIR / "cleaning_report.json"

TEXT_COL = "Email Text"
LABEL_COL = "Email Type"

# Flag for manual inspection, NOT an automatic deletion threshold
LONG_EMAIL_THRESHOLD = 20000


def main():

    print("=" * 65)
    print("PHISHGUARD AI - DATA CLEANING")
    print("=" * 65)

    if not INPUT_PATH.exists():
        print(f"[ERROR] Dataset not found: {INPUT_PATH}")
        return

    df = pd.read_csv(INPUT_PATH)

    original_count = len(df)

    print(f"\nOriginal rows: {original_count:,}")

    # -------------------------------------------------
    # 1. Remove missing and empty text
    # -------------------------------------------------

    text = df[TEXT_COL].fillna("").astype(str).str.strip()

    blank_mask = text.eq("")
    placeholder_mask = text.str.lower().eq("empty")

    invalid_mask = blank_mask | placeholder_mask

    blank_count = int(blank_mask.sum())
    placeholder_count = int(
        (placeholder_mask & ~blank_mask).sum()
    )

    df = df.loc[~invalid_mask].copy()

    # -------------------------------------------------
    # 2. Normalize text for duplicate detection
    # -------------------------------------------------

    df["_normalized_text"] = (
        df[TEXT_COL]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # -------------------------------------------------
    # 3. Check conflicting labels
    # -------------------------------------------------

    label_counts = (
        df.groupby("_normalized_text")[LABEL_COL]
        .nunique()
    )

    conflicting_texts = label_counts[label_counts > 1].index

    conflict_count = len(conflicting_texts)

    if conflict_count > 0:
        print(
            f"\n[WARNING] Found {conflict_count} "
            "conflicting text groups."
        )

        conflict_rows = df[
            df["_normalized_text"].isin(conflicting_texts)
        ]

        conflict_rows.to_csv(
            REPORT_DIR / "conflicting_labels_review.csv",
            index=False
        )

        # Exclude conflicting groups from this clean candidate
        df = df[
            ~df["_normalized_text"].isin(conflicting_texts)
        ].copy()

    # -------------------------------------------------
    # 4. Remove exact normalized-text duplicates
    # -------------------------------------------------

    before_dedup = len(df)

    df = df.drop_duplicates(
        subset=["_normalized_text"],
        keep="first"
    ).copy()

    after_dedup = len(df)
    duplicates_removed = before_dedup - after_dedup

    # -------------------------------------------------
    # 5. Inspect unusually long emails
    # -------------------------------------------------

    df["_text_length"] = df[TEXT_COL].astype(str).str.len()

    long_mask = df["_text_length"] > LONG_EMAIL_THRESHOLD

    long_emails = df.loc[long_mask].copy()

    if len(long_emails):
        long_emails.drop(
            columns=["_normalized_text", "_text_length"],
            errors="ignore"
        ).to_csv(LONG_EMAILS_PATH, index=False)

    # Keep long emails in the clean candidate for now.
    # They are flagged for manual investigation.

    # -------------------------------------------------
    # 6. Save clean dataset
    # -------------------------------------------------

    clean_df = df.drop(
        columns=["_normalized_text", "_text_length"],
        errors="ignore"
    )

    clean_df.to_csv(OUTPUT_PATH, index=False)

    # -------------------------------------------------
    # 7. Save cleaning report
    # -------------------------------------------------

    report = {
        "original_rows": int(original_count),
        "blank_emails_removed": blank_count,
        "placeholder_emails_removed": placeholder_count,
        "conflicting_groups_found": int(conflict_count),
        "rows_before_deduplication": int(before_dedup),
        "duplicate_rows_removed": int(duplicates_removed),
        "final_rows": int(len(clean_df)),
        "long_email_threshold_characters": LONG_EMAIL_THRESHOLD,
        "long_emails_flagged_for_review": int(len(long_emails)),
        "long_emails_removed": 0,
        "final_label_distribution": {
            str(label): int(count)
            for label, count in clean_df[LABEL_COL]
            .value_counts().items()
        }
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # -------------------------------------------------
    # 8. Print summary
    # -------------------------------------------------

    print("\nCLEANING SUMMARY")
    print("-" * 65)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nSaved clean dataset:")
    print(OUTPUT_PATH)

    print("\nSaved cleaning report:")
    print(REPORT_PATH)

    if len(long_emails):
        print("\nLong emails requiring review:")
        print(LONG_EMAILS_PATH)

    print("\n[SUCCESS] Cleaning completed.")
    print("[INFO] Original raw dataset was not modified.")


if __name__ == "__main__":
    main()
