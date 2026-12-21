
from pathlib import Path
import re
import sys
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUEUE_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "near_duplicate_review_queue.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "duplicate_impact_analysis.csv"
)


# ============================================================
# COLUMN HELPERS
# ============================================================

def find_column(df, candidates, required=True):
    """Find a column using a list of possible column names."""

    normalized = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in normalized:
            return normalized[key]

    if required:
        raise ValueError(
            "Could not find a required column.\n"
            f"Expected one of: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def clean_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_id(value):
    """Normalize IDs such as 16070 and 16070.0."""

    value = clean_value(value)

    if not value:
        return ""

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

    except (ValueError, TypeError):
        pass

    return value


def normalize_label(value):
    """Normalize common dataset label names."""

    value = clean_value(value).lower()

    if not value:
        return "UNKNOWN"

    value = re.sub(r"[^a-z0-9]+", " ", value).strip()

    phishing_values = {
        "phishing",
        "phishing email",
        "spam",
        "phishing spam",
        "1",
    }

    legitimate_values = {
        "safe",
        "legitimate",
        "legitimate email",
        "normal",
        "ham",
        "0",
    }

    if value in phishing_values:
        return "PHISHING"

    if value in legitimate_values:
        return "LEGITIMATE"

    return "UNKNOWN"


def normalize_category(value):
    """Normalize automatic review result names."""

    value = clean_value(value).upper()
    value = value.replace(" ", "_").replace("-", "_")

    if not value:
        return "NOT_ANALYZED"

    aliases = {
        "EXACT": "EXACT_DUPLICATE",
        "DUPLICATE": "EXACT_DUPLICATE",
        "NEAR": "NEAR_DUPLICATE",
        "SAME_TEMPLATE": "SAME_TEMPLATE",
        "NOT_DUPLICATE": "NOT_DUPLICATE",
        "UNCERTAIN": "UNCERTAIN",
    }

    return aliases.get(value, value)


# ============================================================
# UNION-FIND
# Counts unique records instead of counting each pair twice.
# ============================================================

class UnionFind:

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):
        self.add(item)

        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])

        return self.parent[item]

    def union(self, first, second):
        root_a = self.find(first)
        root_b = self.find(second)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1

    def unique_count(self):
        return len(self.parent)

    def component_count(self):
        return len({
            self.find(item)
            for item in self.parent
        })


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    print("=" * 75)
    print("PHISHGUARD AI - DUPLICATE IMPACT ANALYSIS")
    print("=" * 75)

    if not QUEUE_FILE.exists():
        print("\nERROR: Review queue file was not found:")
        print(QUEUE_FILE)
        sys.exit(1)

    print(f"\nLoading review queue:\n{QUEUE_FILE}")

    df = pd.read_csv(
        QUEUE_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if df.empty:
        print("\nERROR: The review queue is empty.")
        sys.exit(1)

    print(f"\nTotal queue pairs: {len(df):,}")

    # --------------------------------------------------------
    # Detect required columns
    # --------------------------------------------------------

    dataset_a_col = find_column(
        df,
        [
            "dataset_a",
            "source_a",
            "dataset_1",
            "dataset1",
            "dataset_left",
        ],
    )

    dataset_b_col = find_column(
        df,
        [
            "dataset_b",
            "source_b",
            "dataset_2",
            "dataset2",
            "dataset_right",
        ],
    )

    row_a_col = find_column(
        df,
        [
            "row_id_a",
            "id_a",
            "record_id_a",
            "source_a_row_id",
            "row_a",
        ],
    )

    row_b_col = find_column(
        df,
        [
            "row_id_b",
            "id_b",
            "record_id_b",
            "source_b_row_id",
            "row_b",
        ],
    )

    group_col = find_column(
        df,
        [
            "comparison_group",
            "group",
            "pair_group",
        ],
        required=False,
    )

    category_col = find_column(
        df,
        [
            "auto_category",
            "automatic_category",
            "auto_classification",
            "automatic_classification",
            "auto_result",
            "automatic_result",
            "similarity_category",
        ],
        required=False,
    )

    label_a_col = find_column(
        df,
        [
            "label_a_normalized",
            "normalized_label_a",
            "source_a_label_normalized",
            "original_label_a",
            "label_a",
        ],
        required=False,
    )

    label_b_col = find_column(
        df,
        [
            "label_b_normalized",
            "normalized_label_b",
            "source_b_label_normalized",
            "original_label_b",
            "label_b",
        ],
        required=False,
    )

    # --------------------------------------------------------
    # Normalize fields
    # --------------------------------------------------------

    df["_dataset_a"] = df[dataset_a_col].apply(clean_value)
    df["_dataset_b"] = df[dataset_b_col].apply(clean_value)

    df["_row_a"] = df[row_a_col].apply(normalize_id)
    df["_row_b"] = df[row_b_col].apply(normalize_id)

    if group_col:
        df["_group"] = df[group_col].apply(clean_value)
        df["_group"] = df["_group"].replace("", "UNSPECIFIED")
    else:
        df["_group"] = "ALL_PAIRS"

    if category_col:
        df["_category"] = df[category_col].apply(normalize_category)
    else:
        df["_category"] = "NOT_AVAILABLE"

    if label_a_col and label_b_col:

        df["_label_a"] = df[label_a_col].apply(normalize_label)
        df["_label_b"] = df[label_b_col].apply(normalize_label)

    else:
        df["_label_a"] = "UNKNOWN"
        df["_label_b"] = "UNKNOWN"

    # --------------------------------------------------------
    # Build stable record identifiers
    # --------------------------------------------------------

    def make_record_id(dataset, row_id):

        if not dataset or not row_id:
            return ""

        return f"{dataset}::{row_id}"

    df["_record_a"] = df.apply(
        lambda row: make_record_id(
            row["_dataset_a"],
            row["_row_a"],
        ),
        axis=1,
    )

    df["_record_b"] = df.apply(
        lambda row: make_record_id(
            row["_dataset_b"],
            row["_row_b"],
        ),
        axis=1,
    )

    valid_records = (
        (df["_record_a"] != "")
        & (df["_record_b"] != "")
    )

    invalid_pairs = int((~valid_records).sum())

    if invalid_pairs:
        print(
            "\nWARNING: "
            f"{invalid_pairs} pairs have missing dataset/record IDs."
        )

    df = df[valid_records].copy()

    if df.empty:
        print("\nERROR: No valid pairs could be analyzed.")
        sys.exit(1)

    # --------------------------------------------------------
    # Pair-level label agreement
    # --------------------------------------------------------

    def compare_labels(row):

        label_a = row["_label_a"]
        label_b = row["_label_b"]

        if label_a == "UNKNOWN" or label_b == "UNKNOWN":
            return "UNKNOWN"

        if label_a == label_b:
            return "SAME"

        return "CONFLICT"

    df["_label_agreement"] = df.apply(
        compare_labels,
        axis=1,
    )

    # --------------------------------------------------------
    # Overall unique record counts
    # --------------------------------------------------------

    all_records = set(df["_record_a"]) | set(df["_record_b"])

    duplicate_categories = {
        "EXACT_DUPLICATE",
        "NEAR_DUPLICATE",
        "SAME_TEMPLATE",
    }

    duplicate_df = df[
        df["_category"].isin(duplicate_categories)
    ]

    uncertain_df = df[
        df["_category"] == "UNCERTAIN"
    ]

    not_duplicate_df = df[
        df["_category"] == "NOT_DUPLICATE"
    ]

    def unique_records(frame):

        if frame.empty:
            return set()

        return (
            set(frame["_record_a"])
            | set(frame["_record_b"])
        )

    duplicate_records = unique_records(duplicate_df)
    uncertain_records = unique_records(uncertain_df)

    # --------------------------------------------------------
    # Connected components for duplicate-like pairs
    # --------------------------------------------------------

    duplicate_graph = UnionFind()

    for _, row in duplicate_df.iterrows():

        duplicate_graph.union(
            row["_record_a"],
            row["_record_b"],
        )

    # --------------------------------------------------------
    # Label agreement counts
    # --------------------------------------------------------

    agreement_counts = (
        df["_label_agreement"]
        .value_counts()
        .to_dict()
    )

    same_count = agreement_counts.get("SAME", 0)
    conflict_count = agreement_counts.get("CONFLICT", 0)
    unknown_count = agreement_counts.get("UNKNOWN", 0)

    # --------------------------------------------------------
    # Print overall report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("1. PAIR CLASSIFICATION")
    print("=" * 75)

    category_counts = (
        df["_category"]
        .value_counts()
        .sort_index()
    )

    for category, count in category_counts.items():
        percentage = count / len(df) * 100

        print(
            f"{category:<25} "
            f"{count:>6,} "
            f"({percentage:>6.2f}%)"
        )

    print("\n" + "=" * 75)
    print("2. UNIQUE RECORD IMPACT")
    print("=" * 75)

    print(f"Total valid pairs:                 {len(df):,}")
    print(f"Unique records in all pairs:       {len(all_records):,}")
    print(f"Duplicate-like pairs:              {len(duplicate_df):,}")
    print(f"Unique records in duplicate pairs: {len(duplicate_records):,}")
    print(f"Uncertain pairs:                   {len(uncertain_df):,}")
    print(f"Unique records in uncertain pairs: {len(uncertain_records):,}")
    print(f"Not-duplicate pairs:               {len(not_duplicate_df):,}")

    print(
        "Duplicate connected components:   "
        f"{duplicate_graph.component_count():,}"
    )

    print("\n" + "=" * 75)
    print("3. ORIGINAL LABEL AGREEMENT")
    print("=" * 75)

    print(f"Same labels:       {same_count:,}")
    print(f"Conflicting labels:{conflict_count:>8,}")
    print(f"Unknown labels:    {unknown_count:>8,}")

    print(
        "\nNote: Label agreement measures whether the two source "
        "records have matching labels. It does not verify label correctness."
    )

    # --------------------------------------------------------
    # Group-level report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("4. COMPARISON GROUP IMPACT")
    print("=" * 75)

    output_rows = []

    for group_name, group_df in df.groupby("_group", dropna=False):

        group_duplicate_df = group_df[
            group_df["_category"].isin(duplicate_categories)
        ]

        group_uncertain_df = group_df[
            group_df["_category"] == "UNCERTAIN"
        ]

        group_records = unique_records(group_df)
        group_duplicate_records = unique_records(group_duplicate_df)
        group_uncertain_records = unique_records(group_uncertain_df)

        group_same = int(
            (group_df["_label_agreement"] == "SAME").sum()
        )

        group_conflict = int(
            (group_df["_label_agreement"] == "CONFLICT").sum()
        )

        group_unknown = int(
            (group_df["_label_agreement"] == "UNKNOWN").sum()
        )

        print(f"\nGroup: {group_name}")
        print(f"  Pairs:                  {len(group_df):,}")
        print(f"  Unique records:         {len(group_records):,}")
        print(f"  Duplicate-like pairs:   {len(group_duplicate_df):,}")
        print(f"  Duplicate-like records: {len(group_duplicate_records):,}")
        print(f"  Uncertain pairs:        {len(group_uncertain_df):,}")
        print(f"  Same labels:            {group_same:,}")
        print(f"  Label conflicts:        {group_conflict:,}")
        print(f"  Unknown labels:         {group_unknown:,}")

        output_rows.append({
            "comparison_group": group_name,
            "total_pairs": len(group_df),
            "unique_records": len(group_records),
            "duplicate_like_pairs": len(group_duplicate_df),
            "unique_duplicate_like_records": len(group_duplicate_records),
            "uncertain_pairs": len(group_uncertain_df),
            "unique_uncertain_records": len(group_uncertain_records),
            "same_label_pairs": group_same,
            "conflicting_label_pairs": group_conflict,
            "unknown_label_pairs": group_unknown,
        })

    # --------------------------------------------------------
    # Add overall row and save one report
    # --------------------------------------------------------

    output_rows.append({
        "comparison_group": "OVERALL",
        "total_pairs": len(df),
        "unique_records": len(all_records),
        "duplicate_like_pairs": len(duplicate_df),
        "unique_duplicate_like_records": len(duplicate_records),
        "uncertain_pairs": len(uncertain_df),
        "unique_uncertain_records": len(uncertain_records),
        "same_label_pairs": same_count,
        "conflicting_label_pairs": conflict_count,
        "unknown_label_pairs": unknown_count,
    })

    report = pd.DataFrame(output_rows)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 75)
    print("5. OUTPUT")
    print("=" * 75)

    print("Analysis completed successfully.")
    print(f"\nReport saved to:\n{OUTPUT_FILE}")

    print("\nNo original dataset or review queue was modified.")
    print(
        "This analysis covers only the pairs present in the review queue. "
        "It is not an exhaustive scan of every possible pair in the datasets."
    )

    print("\n" + "=" * 75)


if __name__ == "__main__":
    main()
