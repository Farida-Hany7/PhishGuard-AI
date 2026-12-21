
import pandas as pd
import numpy as np
import hashlib
import re
import unicodedata

from pathlib import Path
from itertools import combinations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILES = {
    "A_PRIMARY_CLEAN": PROCESSED_DIR / "phishing_emails_clean.csv",
    "B_IBM_TRAIN": RAW_DIR / "ibm_phishing_dataset.csv",
    "B_IBM_TEST": RAW_DIR / "ibm_phishing_test.csv",
    "C_E_PHISHGEN": RAW_DIR / "e_phishgen_dataset.csv",
}

# Minimum similarity to save a candidate pair.
MIN_SIMILARITY = 0.80

# Similarity levels for manual review.
HIGH_SIMILARITY = 0.90

# Retrieve the nearest neighbors for each email.
# Increasing this may discover more pairs but increases runtime.
TOP_K = 8

# Process queries in batches to reduce memory usage.
BATCH_SIZE = 500

# Avoid extremely long records consuming excessive memory.
# Long records are truncated for this analysis only.
MAX_TEXT_LENGTH = 6000

# Maximum TF-IDF vocabulary size.
MAX_FEATURES = 100000


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def generate_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def prepare_text(text):
    """
    Limit very long emails for efficient TF-IDF processing.
    The original text is not modified.
    """

    if len(text) <= MAX_TEXT_LENGTH:
        return text

    # Keep the beginning and end of long emails.
    first_part = text[:4500]
    last_part = text[-1500:]

    return first_part + " " + last_part


# =========================================================
# LABEL MAPPING
# =========================================================

def map_label(dataset_name, label):

    if pd.isna(label):
        return None

    label = str(label).strip().lower()

    if dataset_name in [
        "A_PRIMARY_CLEAN",
        "B_IBM_TRAIN",
        "B_IBM_TEST"
    ]:

        if label in {
            "phishing email",
            "phishing",
            "1"
        }:
            return "1"

        if label in {
            "safe email",
            "normal",
            "legitimate",
            "0"
        }:
            return "0"

    # E-PhishGen mapping is not assumed.
    return None


# =========================================================
# LOAD DATASETS
# =========================================================

def load_dataset(dataset_name, file_path):

    print(f"\nLoading {dataset_name}...")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    records = []

    for position, row in df.iterrows():

        # ---------------------------------------------
        # Primary Dataset
        # ---------------------------------------------

        if dataset_name == "A_PRIMARY_CLEAN":

            raw_text = row.get("Email Text", "")
            raw_label = row.get("Email Type", "")
            row_id = position

        # ---------------------------------------------
        # IBM Train / Test
        # ---------------------------------------------

        elif dataset_name in [
            "B_IBM_TRAIN",
            "B_IBM_TEST"
        ]:

            raw_text = row.get("message", "")
            raw_label = row.get("Classify", "")
            row_id = row.get("index", position)

        # ---------------------------------------------
        # E-PhishGen
        # ---------------------------------------------

        elif dataset_name == "C_E_PHISHGEN":

            language = str(
                row.get("Language", "")
            ).strip().lower()

            if language != "en":
                continue

            subject = row.get("Subject", "")
            body = row.get("Body", "")

            subject = (
                "" if pd.isna(subject)
                else str(subject)
            )

            body = (
                "" if pd.isna(body)
                else str(body)
            )

            raw_text = subject + " " + body
            raw_label = row.get("type", "")
            row_id = position

        else:
            raise ValueError(
                f"Unknown dataset: {dataset_name}"
            )

        normalized = normalize_text(raw_text)

        if not normalized:
            continue

        records.append({
            "dataset": dataset_name,
            "row_id": str(row_id),
            "raw_label": str(raw_label),
            "canonical_label": map_label(
                dataset_name,
                raw_label
            ),
            "normalized_text": normalized,
            "text_hash": generate_hash(normalized),
            "model_text": prepare_text(normalized),
            "text_preview": normalized[:500],
            "was_truncated": len(normalized) > MAX_TEXT_LENGTH
        })

    result = pd.DataFrame(records)

    print(f"Valid records: {len(result):,}")
    print(
        f"Unique normalized emails: "
        f"{result['text_hash'].nunique():,}"
    )

    return result


# =========================================================
# LOAD ALL DATASETS
# =========================================================

def load_all_datasets():

    all_frames = []

    for dataset_name, file_path in DATASET_FILES.items():

        df = load_dataset(
            dataset_name,
            file_path
        )

        all_frames.append(df)

    combined = pd.concat(
        all_frames,
        ignore_index=True
    )

    combined.reset_index(drop=True, inplace=True)

    return combined


# =========================================================
# TF-IDF FEATURE EXTRACTION
# =========================================================

def build_tfidf_matrix(df):

    print("\nBuilding TF-IDF character n-grams...")

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32
    )

    matrix = vectorizer.fit_transform(
        df["model_text"].tolist()
    )

    print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")
    print(f"Matrix shape: {matrix.shape}")

    return matrix


# =========================================================
# FIND NEAR DUPLICATES
# =========================================================

def find_near_duplicates(df, matrix):

    print("\nSearching for nearest neighbors...")

    n_records = len(df)

    if n_records < 2:
        return []

    neighbors_count = min(
        TOP_K + 1,
        n_records
    )

    model = NearestNeighbors(
        n_neighbors=neighbors_count,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    model.fit(matrix)

    candidate_pairs = {}

    for start in range(0, n_records, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            n_records
        )

        query_matrix = matrix[start:end]

        distances, indices = model.kneighbors(
            query_matrix,
            return_distance=True
        )

        for local_index in range(end - start):

            source_index = start + local_index

            for distance, neighbor_index in zip(
                distances[local_index],
                indices[local_index]
            ):

                neighbor_index = int(neighbor_index)

                # Ignore self-comparison.
                if source_index == neighbor_index:
                    continue

                # Ignore exact normalized duplicates.
                if (
                    df.iloc[source_index]["text_hash"]
                    ==
                    df.iloc[neighbor_index]["text_hash"]
                ):
                    continue

                similarity = 1.0 - float(distance)

                if similarity < MIN_SIMILARITY:
                    continue

                # Store each pair only once.
                pair = tuple(
                    sorted([
                        source_index,
                        neighbor_index
                    ])
                )

                previous = candidate_pairs.get(pair, 0)

                candidate_pairs[pair] = max(
                    previous,
                    similarity
                )

        print(
            f"Processed {end:,} / {n_records:,} records"
        )

    print(
        f"\nCandidate pairs found: "
        f"{len(candidate_pairs):,}"
    )

    return candidate_pairs


# =========================================================
# BUILD DETAILED RESULTS
# =========================================================

def build_results(df, candidate_pairs):

    results = []

    for (index_a, index_b), similarity in candidate_pairs.items():

        a = df.iloc[index_a]
        b = df.iloc[index_b]

        if similarity >= HIGH_SIMILARITY:
            similarity_level = "HIGH"
        else:
            similarity_level = "MEDIUM"

        results.append({

            "dataset_a": a["dataset"],
            "dataset_b": b["dataset"],

            "row_id_a": a["row_id"],
            "row_id_b": b["row_id"],

            "label_a": a["raw_label"],
            "label_b": b["raw_label"],

            "canonical_label_a": a["canonical_label"],
            "canonical_label_b": b["canonical_label"],

            "similarity": round(similarity, 6),
            "similarity_percentage": round(
                similarity * 100, 2
            ),

            "similarity_level": similarity_level,

            "same_dataset": (
                a["dataset"] == b["dataset"]
            ),

            "same_label": (
                a["canonical_label"] is not None
                and b["canonical_label"] is not None
                and a["canonical_label"] == b["canonical_label"]
            ),

            "text_hash_a": a["text_hash"],
            "text_hash_b": b["text_hash"],

            "text_a_preview": a["text_preview"],
            "text_b_preview": b["text_preview"],

            "text_a_truncated": a["was_truncated"],
            "text_b_truncated": b["was_truncated"],

        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:

        result_df = result_df.sort_values(
            by="similarity",
            ascending=False
        ).reset_index(drop=True)

    return result_df


# =========================================================
# SUMMARY
# =========================================================

def build_summary(results_df, dataset_names):

    summaries = []

    # All possible dataset combinations, including same dataset.
    comparisons = [
        (name, name)
        for name in dataset_names
    ]

    comparisons.extend(
        combinations(dataset_names, 2)
    )

    for dataset_a, dataset_b in comparisons:

        if results_df.empty:
            subset = pd.DataFrame()
        else:
            subset = results_df[
                (
                    (results_df["dataset_a"] == dataset_a)
                    &
                    (results_df["dataset_b"] == dataset_b)
                )
                |
                (
                    (results_df["dataset_a"] == dataset_b)
                    &
                    (results_df["dataset_b"] == dataset_a)
                )
            ]

        summaries.append({

            "dataset_a": dataset_a,
            "dataset_b": dataset_b,

            "near_duplicate_pairs": len(subset),

            "high_similarity_pairs": (
                int(
                    (subset["similarity_level"] == "HIGH").sum()
                )
                if not subset.empty else 0
            ),

            "medium_similarity_pairs": (
                int(
                    (subset["similarity_level"] == "MEDIUM").sum()
                )
                if not subset.empty else 0
            ),

            "average_similarity": (
                round(subset["similarity"].mean(), 4)
                if not subset.empty else 0
            ),

            "maximum_similarity": (
                round(subset["similarity"].max(), 4)
                if not subset.empty else 0
            )

        })

    return pd.DataFrame(summaries)


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("              NEAR-DUPLICATE DETECTION")
    print("=" * 75)

    # 1. Load all datasets.
    df = load_all_datasets()

    print("\nTotal valid records:", f"{len(df):,}")

    # 2. Build TF-IDF features.
    matrix = build_tfidf_matrix(df)

    # 3. Find nearest neighbors.
    candidate_pairs = find_near_duplicates(
        df,
        matrix
    )

    # 4. Build detailed output.
    results_df = build_results(
        df,
        candidate_pairs
    )

    # 5. Build summary.
    dataset_names = list(DATASET_FILES.keys())

    summary_df = build_summary(
        results_df,
        dataset_names
    )

    # 6. Save detailed results.
    details_path = (
        INTERIM_DIR / "near_duplicate_pairs.csv"
    )

    results_df.to_csv(
        details_path,
        index=False
    )

    # 7. Save summary.
    summary_path = (
        INTERIM_DIR / "near_duplicate_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # 8. Save high similarity candidates separately.
    high_path = (
        INTERIM_DIR / "near_duplicate_high_similarity.csv"
    )

    if not results_df.empty:

        high_df = results_df[
            results_df["similarity_level"] == "HIGH"
        ]

    else:
        high_df = pd.DataFrame()

    high_df.to_csv(
        high_path,
        index=False
    )

    # 9. Print results.
    print("\n" + "=" * 75)
    print("                  ANALYSIS SUMMARY")
    print("=" * 75)

    print(
        summary_df.to_string(index=False)
    )

    print("\nTotal candidate pairs:", len(results_df))

    if not results_df.empty:

        print(
            "High similarity pairs:",
            int(
                (results_df["similarity_level"] == "HIGH").sum()
            )
        )

        print(
            "Medium similarity pairs:",
            int(
                (results_df["similarity_level"] == "MEDIUM").sum()
            )
        )

        print("\nTop 10 candidate pairs:")

        print(
            results_df[
                [
                    "dataset_a",
                    "dataset_b",
                    "similarity_percentage",
                    "similarity_level"
                ]
            ].head(10).to_string(index=False)
        )

    print("\nGenerated files:")

    print(details_path)
    print(summary_path)
    print(high_path)

    print("\nNo original dataset was modified.")

    print("\nIMPORTANT:")
    print(
        "Similarity scores are lexical candidates, "
        "not proof of semantic duplication."
    )

    print(
        "Review the results before removing any records."
    )


if __name__ == "__main__":
    main()
