
import json
import hashlib
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "A_PRIMARY_RAW": {
        "path": RAW_DIR / "phishing_email_dataset.csv",
        "text_columns": ["Email Text"],
        "label_column": "Email Type",
    },
    "A_PRIMARY_CLEAN": {
        "path": ROOT / "data" / "processed" / "phishing_emails_clean.csv",
        "text_columns": ["Email Text"],
        "label_column": "Email Type",
    },
    "B_IBM_TRAIN": {
        "path": RAW_DIR / "ibm_phishing_dataset.csv",
        "text_columns": ["message"],
        "label_column": "Classify",
    },
    "B_IBM_TEST": {
        "path": RAW_DIR / "ibm_phishing_test.csv",
        "text_columns": ["message"],
        "label_column": "Classify",
    },
    "C_E_PHISHGEN": {
        "path": RAW_DIR / "e_phishgen_dataset.csv",
        "text_columns": ["Subject", "Body"],
        "label_column": "type",
        "language_column": "Language",
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""

    return " ".join(str(value).lower().split())


def sha256_text(value):
    return hashlib.sha256(
        value.encode("utf-8", errors="ignore")
    ).hexdigest()


def safe_value_counts(series):
    return {
        str(key): int(value)
        for key, value in series.value_counts(
            dropna=False
        ).items()
    }


# ============================================================
# DATASET AUDIT
# ============================================================

def audit_dataset(name, config):

    file_path = config["path"]

    print("\n" + "=" * 75)
    print(f"DATASET AUDIT: {name}")
    print("=" * 75)

    if not file_path.exists():
        print(f"[ERROR] File not found: {file_path}")

        return {
            "status": "missing",
            "file": str(file_path)
        }

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    print(f"File: {file_path.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    # --------------------------------------------------------
    # Column validation
    # --------------------------------------------------------

    required_columns = (
        config["text_columns"] + [config["label_column"]]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("[ERROR] Missing required columns:", missing_columns)

        return {
            "status": "invalid_schema",
            "rows": int(len(df)),
            "columns": list(df.columns),
            "missing_required_columns": missing_columns
        }

    # --------------------------------------------------------
    # Text construction for audit only
    # --------------------------------------------------------

    text_parts = []

    for column in config["text_columns"]:
        text_parts.append(
            df[column].fillna("").astype(str).str.strip()
        )

    combined_text = text_parts[0]

    for part in text_parts[1:]:
        combined_text = combined_text + "\n" + part

    normalized = combined_text.map(normalize_text)

    # --------------------------------------------------------
    # Missing and empty analysis
    # --------------------------------------------------------

    missing_by_column = {
        col: int(df[col].isna().sum())
        for col in required_columns
    }

    empty_text_count = int(normalized.eq("").sum())

    placeholder_count = int(
        normalized.str.lower().eq("empty").sum()
    )

    # --------------------------------------------------------
    # Duplicate analysis
    # --------------------------------------------------------

    hashes = normalized.map(sha256_text)

    valid_hashes = hashes[normalized.ne("")]

    duplicate_rows = int(
        valid_hashes.duplicated().sum()
    )

    duplicate_groups = int(
        valid_hashes.value_counts().gt(1).sum()
    )

    # Conflicting labels for identical normalized messages
    duplicate_check = pd.DataFrame({
        "text_hash": hashes,
        "label": df[config["label_column"]].astype("string")
    })

    duplicate_check = duplicate_check[
        duplicate_check["text_hash"].isin(valid_hashes)
    ]

    label_counts_per_text = (
        duplicate_check.groupby("text_hash")["label"]
        .nunique(dropna=False)
    )

    conflicting_groups = int(
        label_counts_per_text.gt(1).sum()
    )

    # --------------------------------------------------------
    # Text length statistics
    # --------------------------------------------------------

    text_lengths = combined_text.str.len()

    length_stats = {
        "minimum": int(text_lengths.min()),
        "maximum": int(text_lengths.max()),
        "mean": round(float(text_lengths.mean()), 2),
        "median": round(float(text_lengths.median()), 2),
        "std": round(float(text_lengths.std()), 2),
        "over_10000": int((text_lengths > 10000).sum()),
        "over_20000": int((text_lengths > 20000).sum()),
    }

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    label_distribution = safe_value_counts(
        df[config["label_column"]]
    )

    # --------------------------------------------------------
    # Language distribution
    # --------------------------------------------------------

    language_distribution = None

    language_column = config.get("language_column")

    if language_column and language_column in df.columns:
        language_distribution = safe_value_counts(
            df[language_column]
        )

    # --------------------------------------------------------
    # Print report
    # --------------------------------------------------------

    print("\nMissing values:")
    print(json.dumps(missing_by_column, indent=4))

    print(f"\nEmpty messages: {empty_text_count:,}")
    print(f"Placeholder messages: {placeholder_count:,}")

    print("\nLabel distribution:")
    print(json.dumps(label_distribution, indent=4))

    print(f"\nDuplicate rows: {duplicate_rows:,}")
    print(f"Duplicate groups: {duplicate_groups:,}")
    print(f"Conflicting label groups: {conflicting_groups:,}")

    print("\nText length statistics:")
    print(json.dumps(length_stats, indent=4))

    if language_distribution is not None:
        print("\nLanguage distribution:")
        print(json.dumps(language_distribution, indent=4))

    # --------------------------------------------------------
    # Save individual report
    # --------------------------------------------------------

    report = {
        "dataset": name,
        "status": "success",
        "file": file_path.name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "text_columns": config["text_columns"],
        "label_column": config["label_column"],
        "missing_values": missing_by_column,
        "empty_messages": empty_text_count,
        "placeholder_messages": placeholder_count,
        "label_distribution": label_distribution,
        "duplicate_rows": duplicate_rows,
        "duplicate_groups": duplicate_groups,
        "conflicting_label_groups": conflicting_groups,
        "text_length_statistics": length_stats,
        "language_distribution": language_distribution,
    }

    return report


# ============================================================
# IBM TRAIN / TEST OVERLAP
# ============================================================

def check_ibm_split_overlap():

    print("\n" + "=" * 75)
    print("IBM TRAIN / TEST OVERLAP CHECK")
    print("=" * 75)

    train_path = RAW_DIR / "ibm_phishing_dataset.csv"
    test_path = RAW_DIR / "ibm_phishing_test.csv"

    if not train_path.exists() or not test_path.exists():
        return {
            "status": "missing_files"
        }

    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)

    train_hashes = set(
        train["message"].map(normalize_text).map(sha256_text)
    )

    test_hashes = set(
        test["message"].map(normalize_text).map(sha256_text)
    )

    overlap = train_hashes.intersection(test_hashes)

    result = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "unique_train_messages": len(train_hashes),
        "unique_test_messages": len(test_hashes),
        "overlapping_unique_messages": len(overlap),
    }

    print(json.dumps(result, indent=4))

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PHISHGUARD - ALL DATASETS AUDIT")
    print("=" * 75)

    all_reports = {}

    for name, config in DATASETS.items():

        try:
            all_reports[name] = audit_dataset(name, config)

        except Exception as error:
            print(f"\n[ERROR] Audit failed for {name}")
            print(str(error))

            all_reports[name] = {
                "status": "failed",
                "error": str(error)
            }

    # IBM split overlap
    all_reports["IBM_TRAIN_TEST_OVERLAP"] = (
        check_ibm_split_overlap()
    )

    # --------------------------------------------------------
    # Save JSON report
    # --------------------------------------------------------

    json_path = INTERIM_DIR / "all_datasets_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_reports,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Save summary CSV
    # --------------------------------------------------------

    summary_rows = []

    for name, report in all_reports.items():

        if report.get("status") != "success":
            continue

        summary_rows.append({
            "dataset": name,
            "rows": report["rows"],
            "empty_messages": report["empty_messages"],
            "duplicate_rows": report["duplicate_rows"],
            "duplicate_groups": report["duplicate_groups"],
            "conflicting_label_groups":
                report["conflicting_label_groups"],
            "maximum_text_length":
                report["text_length_statistics"]["maximum"],
        })

    summary_df = pd.DataFrame(summary_rows)

    csv_path = INTERIM_DIR / "all_datasets_summary.csv"

    summary_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("AUDIT COMPLETED")
    print("=" * 75)

    print(f"JSON report: {json_path}")
    print(f"CSV summary: {csv_path}")

    print("\nDataset statuses:")

    for name, report in all_reports.items():
        print(f"{name}: {report.get('status')}")

    print("\nNo original dataset files were modified.")


if __name__ == "__main__":
    main()
