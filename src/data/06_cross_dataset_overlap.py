import pandas as pd
import hashlib
import json
import re
import unicodedata

from pathlib import Path
from itertools import combinations


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# DATASET FILES
# =========================================================

DATASET_FILES = {
    "A_PRIMARY_CLEAN": PROCESSED_DIR / "phishing_emails_clean.csv",
    "B_IBM_TRAIN": RAW_DIR / "ibm_phishing_dataset.csv",
    "B_IBM_TEST": RAW_DIR / "ibm_phishing_test.csv",
    "C_E_PHISHGEN": RAW_DIR / "e_phishgen_dataset.csv",
}


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """
    Normalize email text for exact normalized-text comparison.

    This does NOT perform semantic or near-duplicate matching.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Lowercase
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def generate_hash(text):
    """Generate SHA256 hash for normalized email text."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# =========================================================
# LABEL MAPPING
# =========================================================

def map_label(dataset_name, label):
    """
    Map labels only when their meaning is known.

    0 = Legitimate
    1 = Phishing

    E-PhishGen mapping is intentionally left unknown.
    """

    if pd.isna(label):
        return None

    label = str(label).strip().lower()

    if dataset_name in ["A_PRIMARY_CLEAN", "B_IBM_TRAIN", "B_IBM_TEST"]:

        phishing_labels = {
            "phishing email",
            "phishing",
            "1"
        }

        legitimate_labels = {
            "safe email",
            "normal",
            "legitimate",
            "0"
        }

        if label in phishing_labels:
            return 1

        if label in legitimate_labels:
            return 0

    # Do not assume E-PhishGen type meaning.
    return None


# =========================================================
# LOAD DATASETS
# =========================================================

def load_dataset(dataset_name, file_path):

    print(f"\nLoading: {dataset_name}")
    print(f"File: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found:\n{file_path}"
        )

    df = pd.read_csv(file_path)

    records = []

    for position, row in df.iterrows():

        # -------------------------------------------------
        # Dataset A
        # -------------------------------------------------

        if dataset_name == "A_PRIMARY_CLEAN":

            text = row.get("Email Text", "")
            label = row.get("Email Type", "")

            row_id = position

        # -------------------------------------------------
        # Dataset B - IBM Train / Test
        # -------------------------------------------------

        elif dataset_name in ["B_IBM_TRAIN", "B_IBM_TEST"]:

            text = row.get("message", "")
            label = row.get("Classify", "")

            row_id = row.get("index", position)

        # -------------------------------------------------
        # Dataset C - E-PhishGen
        # -------------------------------------------------

        elif dataset_name == "C_E_PHISHGEN":

            language = str(row.get("Language", "")).strip().lower()

            # Keep English records only
            if language != "en":
                continue

            subject = row.get("Subject", "")
            body = row.get("Body", "")

            subject = "" if pd.isna(subject) else str(subject)
            body = "" if pd.isna(body) else str(body)

            text = subject + " " + body

            label = row.get("type", "")

            row_id = position

        else:
            raise ValueError(
                f"Unknown dataset: {dataset_name}"
            )

        normalized = normalize_text(text)

        # Ignore empty records
        if not normalized:
            continue

        records.append({
            "dataset": dataset_name,
            "row_id": str(row_id),
            "raw_label": str(label),
            "canonical_label": map_label(dataset_name, label),
            "normalized_text": normalized,
            "text_hash": generate_hash(normalized),
            "text_preview": normalized[:500]
        })

    result = pd.DataFrame(records)

    print(f"Valid records loaded: {len(result):,}")
    print(f"Unique normalized emails: {result['text_hash'].nunique():,}")

    return result


# =========================================================
# SUMMARIZE UNIQUE EMAILS
# =========================================================

def summarize_dataset(df):

    grouped = (
        df.groupby("text_hash")
        .agg(
            row_count=("row_id", "count"),
            row_ids=("row_id", lambda x: " | ".join(x.astype(str))),
            raw_labels=("raw_label", lambda x: " | ".join(sorted(set(x.astype(str))))),
            canonical_labels=(
                "canonical_label",
                lambda x: " | ".join(
                    sorted(set(str(v) for v in x if pd.notna(v)))
                )
            ),
            text_preview=("text_preview", "first")
        )
        .reset_index()
    )

    return grouped


# =========================================================
# PAIRWISE OVERLAP
# =========================================================

def compare_datasets(dataset_a_name, dataset_a, dataset_b_name, dataset_b):

    grouped_a = summarize_dataset(dataset_a)
    grouped_b = summarize_dataset(dataset_b)

    merged = grouped_a.merge(
        grouped_b,
        on="text_hash",
        how="inner",
        suffixes=("_a", "_b")
    )

    unique_overlap = len(merged)

    rows_overlap_a = int(merged["row_count_a"].sum())
    rows_overlap_b = int(merged["row_count_b"].sum())

    total_rows_a = len(dataset_a)
    total_rows_b = len(dataset_b)

    unique_a = dataset_a["text_hash"].nunique()
    unique_b = dataset_b["text_hash"].nunique()

    unique_overlap_pct_a = (
        unique_overlap / unique_a * 100 if unique_a else 0
    )

    unique_overlap_pct_b = (
        unique_overlap / unique_b * 100 if unique_b else 0
    )

    row_overlap_pct_a = (
        rows_overlap_a / total_rows_a * 100 if total_rows_a else 0
    )

    row_overlap_pct_b = (
        rows_overlap_b / total_rows_b * 100 if total_rows_b else 0
    )

    # -----------------------------------------------------
    # Check label conflicts only when both mappings exist
    # -----------------------------------------------------

    comparable_labels = 0
    label_conflicts = 0

    for _, row in merged.iterrows():

        labels_a = {
            value.strip()
            for value in str(row["canonical_labels_a"]).split("|")
            if value.strip() in ["0", "1"]
        }

        labels_b = {
            value.strip()
            for value in str(row["canonical_labels_b"]).split("|")
            if value.strip() in ["0", "1"]
        }

        if labels_a and labels_b:

            comparable_labels += 1

            if labels_a.isdisjoint(labels_b):
                label_conflicts += 1

    summary = {
        "dataset_a": dataset_a_name,
        "dataset_b": dataset_b_name,

        "valid_rows_a": total_rows_a,
        "valid_rows_b": total_rows_b,

        "unique_emails_a": int(unique_a),
        "unique_emails_b": int(unique_b),

        "unique_overlapping_emails": int(unique_overlap),

        "overlapping_rows_a": rows_overlap_a,
        "overlapping_rows_b": rows_overlap_b,

        "unique_overlap_percentage_a": round(unique_overlap_pct_a, 4),
        "unique_overlap_percentage_b": round(unique_overlap_pct_b, 4),

        "row_overlap_percentage_a": round(row_overlap_pct_a, 4),
        "row_overlap_percentage_b": round(row_overlap_pct_b, 4),

        "comparable_label_groups": comparable_labels,
        "label_conflict_groups": label_conflicts
    }

    # -----------------------------------------------------
    # Detailed overlap records
    # -----------------------------------------------------

    details = []

    for _, row in merged.iterrows():

        details.append({
            "dataset_a": dataset_a_name,
            "dataset_b": dataset_b_name,

            "text_hash": row["text_hash"],

            "rows_in_a": row["row_count_a"],
            "rows_in_b": row["row_count_b"],

            "row_ids_a": row["row_ids_a"],
            "row_ids_b": row["row_ids_b"],

            "raw_labels_a": row["raw_labels_a"],
            "raw_labels_b": row["raw_labels_b"],

            "canonical_labels_a": row["canonical_labels_a"],
            "canonical_labels_b": row["canonical_labels_b"],

            "text_preview": row["text_preview_a"]
        })

    return summary, details


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("             CROSS-DATASET OVERLAP ANALYSIS")
    print("=" * 75)

    # -----------------------------------------------------
    # Load all datasets
    # -----------------------------------------------------

    datasets = {}

    for dataset_name, file_path in DATASET_FILES.items():

        datasets[dataset_name] = load_dataset(
            dataset_name,
            file_path
        )

    # -----------------------------------------------------
    # Compare every dataset pair
    # -----------------------------------------------------

    summaries = []
    all_details = []

    dataset_names = list(datasets.keys())

    for name_a, name_b in combinations(dataset_names, 2):

        print("\n" + "-" * 75)
        print(f"Comparing {name_a} vs {name_b}")

        summary, details = compare_datasets(
            name_a,
            datasets[name_a],
            name_b,
            datasets[name_b]
        )

        summaries.append(summary)
        all_details.extend(details)

        print(
            "Unique overlapping emails:",
            f"{summary['unique_overlapping_emails']:,}"
        )

        print(
            "Label conflict groups:",
            f"{summary['label_conflict_groups']:,}"
        )

    # -----------------------------------------------------
    # Save summary CSV
    # -----------------------------------------------------

    summary_df = pd.DataFrame(summaries)

    summary_path = (
        INTERIM_DIR / "cross_dataset_overlap_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------
    # Save detailed overlaps CSV
    # -----------------------------------------------------

    details_path = (
        INTERIM_DIR / "cross_dataset_overlaps.csv"
    )

    details_df = pd.DataFrame(all_details)

    details_df.to_csv(
        details_path,
        index=False
    )

    # -----------------------------------------------------
    # Save JSON report
    # -----------------------------------------------------

    report = {
        "analysis": "Exact normalized-text cross-dataset overlap",
        "normalization": [
            "Unicode NFKC",
            "Lowercase",
            "Collapse consecutive whitespace",
            "Trim leading and trailing whitespace"
        ],
        "important_notes": [
            "This analysis detects exact normalized-text matches only.",
            "It does not detect semantic or near-duplicate emails.",
            "E-PhishGen label mapping has not been assumed.",
            "No original dataset was modified."
        ],
        "datasets": {
            name: {
                "valid_rows": int(len(df)),
                "unique_normalized_emails": int(df["text_hash"].nunique())
            }
            for name, df in datasets.items()
        },
        "pairwise_comparisons": summaries
    }

    json_path = (
        INTERIM_DIR / "cross_dataset_overlap_report.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("                 ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nSUMMARY:")
    print(
        summary_df[
            [
                "dataset_a",
                "dataset_b",
                "unique_overlapping_emails",
                "label_conflict_groups"
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")

    print(f"1. {summary_path}")
    print(f"2. {details_path}")
    print(f"3. {json_path}")

    print("\nNo original dataset was modified.")


if __name__ == "__main__":
    main()