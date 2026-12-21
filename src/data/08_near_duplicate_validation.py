
from pathlib import Path
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "near_duplicate_pairs.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "interim"

OUTPUT_REVIEW = (
    OUTPUT_DIR
    / "near_duplicate_review_queue.csv"
)

RANDOM_STATE = 42

# Maximum number of pairs selected from each comparison group
SAMPLE_LIMITS = {
    "A_PRIMARY_CLEAN": 300,
    "A_IBM": 150,
    "IBM_TRAIN_TEST": 100,
    "OTHER": 50,
}

SIMILARITY_BANDS = [
    (99.0, 100.01, "VERY_HIGH"),
    (95.0, 99.0, "HIGH"),
    (90.0, 95.0, "MEDIUM_HIGH"),
    (80.0, 90.0, "MEDIUM"),
]

VALID_REVIEW_LABELS = {
    "EXACT_DUPLICATE",
    "NEAR_DUPLICATE",
    "SAME_TEMPLATE",
    "NOT_DUPLICATE",
    "UNCERTAIN",
}

REVIEW_INSTRUCTIONS = (
    "Choose: EXACT_DUPLICATE, NEAR_DUPLICATE, "
    "SAME_TEMPLATE, NOT_DUPLICATE, or UNCERTAIN. "
    "Inspect both full original emails before deciding."
)

# This note was automatically inserted by an earlier script.
# It is not a human review comment.
OLD_AUTOMATIC_NOTE = (
    "Similarity score is not sufficient for a final decision."
    " Inspect the full original emails."
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def identify_comparison(row):
    """Categorize a pair according to its source datasets."""

    a = str(row["dataset_a"])
    b = str(row["dataset_b"])

    datasets = {a, b}

    if datasets == {"A_PRIMARY_CLEAN"}:
        return "A_PRIMARY_CLEAN"

    if (
        "A_PRIMARY_CLEAN" in datasets
        and (
            "B_IBM_TRAIN" in datasets
            or "B_IBM_TEST" in datasets
        )
    ):
        return "A_IBM"

    if datasets == {"B_IBM_TRAIN", "B_IBM_TEST"}:
        return "IBM_TRAIN_TEST"

    return "OTHER"


def get_similarity_band(score):
    """Return the similarity band for a candidate pair."""

    for lower, upper, band_name in SIMILARITY_BANDS:
        if lower <= score < upper:
            return band_name

    return "BELOW_80"


def create_pair_key(row):
    """
    Create a stable identifier for a pair.

    This allows the script to identify the same pair
    when it updates the existing review queue.
    """

    return (
        f"{row['dataset_a']}|"
        f"{row['dataset_b']}|"
        f"{row['row_id_a']}|"
        f"{row['row_id_b']}"
    )


def select_representative_pairs(group, limit):
    """
    Select candidates from different similarity bands.

    Sampling is performed without using the result index
    as a reference to the original dataframe.
    """

    selected_parts = []

    remaining = limit

    for lower, upper, band_name in SIMILARITY_BANDS:

        if remaining <= 0:
            break

        band = group[
            (group["similarity_percentage"] >= lower)
            & (group["similarity_percentage"] < upper)
        ].copy()

        if band.empty:
            continue

        band_limit = max(
            1,
            limit // len(SIMILARITY_BANDS)
        )

        band_limit = min(
            band_limit,
            remaining,
            len(band)
        )

        sampled = band.sample(
            n=band_limit,
            random_state=RANDOM_STATE
        ).copy()

        sampled["similarity_band"] = band_name

        selected_parts.append(sampled)

        remaining -= len(sampled)

    if not selected_parts:
        return pd.DataFrame(columns=group.columns)

    result = pd.concat(
        selected_parts,
        ignore_index=True
    )

    # Fill remaining places using the highest similarities.
    if remaining > 0:

        selected_keys = set(
            result.apply(create_pair_key, axis=1)
        )

        remaining_candidates = group[
            ~group.apply(create_pair_key, axis=1).isin(
                selected_keys
            )
        ].sort_values(
            "similarity_percentage",
            ascending=False
        ).head(remaining).copy()

        if not remaining_candidates.empty:

            remaining_candidates["similarity_band"] = (
                remaining_candidates[
                    "similarity_percentage"
                ].apply(get_similarity_band)
            )

            result = pd.concat(
                [result, remaining_candidates],
                ignore_index=True
            )

    return result


def prepare_new_review_queue(df):
    """
    Create the initial review sample.

    This function is used ONLY when the review queue
    does not already exist.
    """

    print("\n[3] Selecting initial review sample...")

    selected_groups = []

    for group_name, limit in SAMPLE_LIMITS.items():

        group = df[
            df["comparison_group"] == group_name
        ].copy()

        if group.empty:
            continue

        sampled = select_representative_pairs(
            group,
            limit
        )

        if not sampled.empty:

            selected_groups.append(sampled)

            print(
                f"  {group_name:<20} "
                f"{len(sampled):>5,} selected "
                f"(from {len(group):,})"
            )

    if not selected_groups:
        raise ValueError(
            "No candidate pairs were selected."
        )

    review = pd.concat(
        selected_groups,
        ignore_index=True
    )

    review = review.drop_duplicates(
        subset=[
            "dataset_a",
            "dataset_b",
            "row_id_a",
            "row_id_b",
        ]
    )

    review = review.sort_values(
        [
            "comparison_group",
            "similarity_percentage",
        ],
        ascending=[True, False]
    ).reset_index(drop=True)

    return review


def ensure_review_columns(review):
    """
    Add missing review columns without deleting
    any existing columns or human decisions.
    """

    if "review_label" not in review.columns:
        review["review_label"] = ""

    if "review_notes" not in review.columns:
        review["review_notes"] = ""

    if "review_status" not in review.columns:
        review["review_status"] = "NOT_REVIEWED"

    if "review_instructions" not in review.columns:
        review["review_instructions"] = REVIEW_INSTRUCTIONS

    if "review_id" not in review.columns:
        review["review_id"] = ""

    if "comparison_group" not in review.columns:
        review["comparison_group"] = review.apply(
            identify_comparison,
            axis=1
        )

    if "similarity_band" not in review.columns:
        review["similarity_band"] = review[
            "similarity_percentage"
        ].apply(get_similarity_band)

    return review


def normalize_review_decisions(review):
    """
    Preserve valid human decisions.

    Blank labels remain blank.
    UNCERTAIN is a valid human decision,
    not an automatic default.
    """

    review["review_label"] = (
        review["review_label"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    review["review_notes"] = (
        review["review_notes"]
        .fillna("")
        .astype(str)
    )

    # Remove only the known automatic note from the
    # earlier version. Keep other notes unchanged.
    review.loc[
        review["review_notes"].str.strip()
        == OLD_AUTOMATIC_NOTE,
        "review_notes"
    ] = ""

    invalid_labels = (
        review["review_label"].ne("")
        & ~review["review_label"].isin(
            VALID_REVIEW_LABELS
        )
    )

    if invalid_labels.any():

        invalid_values = (
            review.loc[
                invalid_labels,
                "review_label"
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Invalid review labels found: "
            f"{invalid_values}\n"
            "Correct these labels before running the script."
        )

    # A row is REVIEWED only when a valid human decision exists.
    review["review_status"] = review[
        "review_label"
    ].apply(
        lambda value: (
            "REVIEWED" if value else "NOT_REVIEWED"
        )
    )

    # Preserve existing instructions if they are not empty.
    review["review_instructions"] = (
        review["review_instructions"]
        .fillna("")
        .astype(str)
    )

    empty_instructions = (
        review["review_instructions"].str.strip() == ""
    )

    review.loc[
        empty_instructions,
        "review_instructions"
    ] = REVIEW_INSTRUCTIONS

    return review


def add_review_ids(review):
    """Add stable IDs without changing pair information."""

    required = [
        "dataset_a",
        "dataset_b",
        "row_id_a",
        "row_id_b",
    ]

    missing = [
        col for col in required
        if col not in review.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot generate review IDs. Missing: {missing}"
        )

    review["review_id"] = review.apply(
        create_pair_key,
        axis=1
    )

    return review


def arrange_columns(review):
    """Put the most useful review columns first."""

    preferred_columns = [
        "review_id",
        "comparison_group",
        "dataset_a",
        "dataset_b",
        "row_id_a",
        "row_id_b",
        "similarity_percentage",
        "similarity_band",
        "text_a_truncated",
        "text_b_truncated",
        "text_a_preview",
        "text_b_preview",
        "review_label",
        "review_notes",
        "review_status",
        "review_instructions",
    ]

    first_columns = [
        col for col in preferred_columns
        if col in review.columns
    ]

    additional_columns = [
        col for col in review.columns
        if col not in first_columns
    ]

    return review[
        first_columns + additional_columns
    ]


# ============================================================
# REPORTING
# ============================================================

def print_review_report(review, mode):

    total = len(review)

    reviewed = (
        review["review_status"] == "REVIEWED"
    ).sum()

    not_reviewed = (
        review["review_status"] == "NOT_REVIEWED"
    ).sum()

    print("\n" + "=" * 75)
    print("NEAR-DUPLICATE VALIDATION REVIEW REPORT")
    print("=" * 75)

    print(f"\nOperation: {mode}")

    print(f"Total review pairs: {total:,}")
    print(f"Reviewed pairs: {reviewed:,}")
    print(f"Not reviewed pairs: {not_reviewed:,}")

    print("\nReview status:")
    print(
        review["review_status"]
        .value_counts()
        .to_string()
    )

    print("\nHuman review labels:")

    labeled = review[
        review["review_label"] != ""
    ]

    if labeled.empty:
        print("No human review decisions have been entered yet.")

    else:
        print(
            labeled["review_label"]
            .value_counts()
            .to_string()
        )

    print("\nPairs by comparison group:")

    print(
        review["comparison_group"]
        .value_counts()
        .to_string()
    )

    print("\nPairs by similarity band:")

    print(
        review["similarity_band"]
        .value_counts()
        .to_string()
    )

    print("\nImportant:")
    print("- Similarity score is not a final duplicate decision.")
    print("- same_label does not mean duplicate.")
    print("- Review the full original emails before deciding.")
    print("- SAME_TEMPLATE is not automatically a duplicate.")
    print("- UNCERTAIN must be selected by a human reviewer.")
    print("- Do not delete records based on this review queue.")

    print("\nReview queue:")
    print(OUTPUT_REVIEW)

    print("\n" + "=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("       NEAR-DUPLICATE VALIDATION")
    print("=" * 75)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # CASE 1: Existing review queue
    # --------------------------------------------------------

    if OUTPUT_REVIEW.exists():

        print("\n[1] Existing review queue found.")

        print("Updating the existing file.")
        print("The script will NOT generate a new sample.")

        review = pd.read_csv(
            OUTPUT_REVIEW,
            keep_default_na=False,
            low_memory=False
        )

        print(
            f"Existing review pairs: {len(review):,}"
        )

        mode = "EXISTING QUEUE UPDATED"

    # --------------------------------------------------------
    # CASE 2: No review queue exists yet
    # --------------------------------------------------------

    else:

        print("\n[1] No existing review queue found.")

        if not INPUT_FILE.exists():

            raise FileNotFoundError(
                f"Candidate pairs file not found:\n"
                f"{INPUT_FILE}\n\n"
                "Run 07_near_duplicate_detection.py first."
            )

        print("\n[2] Loading candidate pairs...")

        df = pd.read_csv(
            INPUT_FILE,
            low_memory=False
        )

        required_columns = [
            "dataset_a",
            "dataset_b",
            "similarity_percentage",
            "row_id_a",
            "row_id_b",
            "text_a_preview",
            "text_b_preview",
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: {missing_columns}\n"
                f"Available columns: {list(df.columns)}"
            )

        print(
            f"Total candidate pairs: {len(df):,}"
        )

        df["similarity_percentage"] = pd.to_numeric(
            df["similarity_percentage"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["similarity_percentage"]
        ).copy()

        df["comparison_group"] = df.apply(
            identify_comparison,
            axis=1
        )

        review = prepare_new_review_queue(df)

        # Initialize review fields only for a new queue.
        review["review_label"] = ""
        review["review_notes"] = ""
        review["review_status"] = "NOT_REVIEWED"
        review["review_instructions"] = REVIEW_INSTRUCTIONS

        mode = "NEW REVIEW QUEUE CREATED"

    # --------------------------------------------------------
    # COMMON UPDATE OPERATIONS
    # --------------------------------------------------------

    print("\n[3] Preparing review columns...")

    review = ensure_review_columns(review)

    review = normalize_review_decisions(review)

    review = add_review_ids(review)

    review = arrange_columns(review)

    # --------------------------------------------------------
    # SAVE TO THE SAME FILE
    # --------------------------------------------------------

    print("\n[4] Saving the updated review queue...")

    review.to_csv(
        OUTPUT_REVIEW,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nReview queue saved successfully.")

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print_review_report(
        review,
        mode
    )


if __name__ == "__main__":
    main()
