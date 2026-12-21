
from pathlib import Path
import re
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_A = ROOT / "data/processed/phishing_emails_clean.csv"
DATA_C = ROOT / "data/raw/e_phishgen_dataset.csv"

OUTPUT = ROOT / "data/processed/phishing_training_dataset.csv"
TEMP_OUTPUT = OUTPUT.with_suffix(".tmp.csv")

RANDOM_STATE = 42


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# LABEL MAPPING
# ============================================================

def map_label(value):
    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    legitimate_labels = {
        "safe",
        "safe email",
        "legitimate",
        "legitimate email",
        "normal",
        "ham",
        "0"
    }

    phishing_labels = {
        "phishing",
        "phishing email",
        "spam",
        "1"
    }

    if value in legitimate_labels:
        return "LEGITIMATE"

    if value in phishing_labels:
        return "PHISHING"

    return None


# ============================================================
# LOAD DATASET A
# ============================================================

def load_dataset_a():

    print("\nLoading Dataset A...")

    df = pd.read_csv(DATA_A)

    df["text"] = df["Email Text"].fillna("").astype(str)
    df["label"] = df["Email Type"].apply(map_label)

    df["normalized_text"] = df["text"].apply(normalize_text)

    before = len(df)

    # Remove invalid records
    df = df[
        (df["normalized_text"] != "") &
        (df["label"].notna())
    ].copy()

    invalid_removed = before - len(df)

    # Remove texts that appear with conflicting labels
    label_counts = df.groupby("normalized_text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index

    conflict_removed = df["normalized_text"].isin(conflicting_texts).sum()

    df = df[
        ~df["normalized_text"].isin(conflicting_texts)
    ].copy()

    # Remove exact duplicate messages
    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["normalized_text"],
        keep="first"
    )

    duplicates_removed = before_duplicates - len(df)

    df = df[["text", "label", "normalized_text"]].copy()
    df["source"] = "A_PRIMARY_CLEAN"

    print(f"Original rows: {before}")
    print(f"Invalid rows removed: {invalid_removed}")
    print(f"Conflicting-label rows removed: {conflict_removed}")
    print(f"Duplicate rows removed: {duplicates_removed}")
    print(f"Usable records: {len(df)}")

    print("\nDataset A labels:")
    print(df["label"].value_counts().to_string())

    return df


# ============================================================
# LOAD DATASET C - EXTERNAL TEST
# ============================================================

def load_dataset_c(dataset_a):

    print("\nLoading Dataset C...")

    df = pd.read_csv(DATA_C)

    # Language is stored as en, it, de, etc.
    df["language_normalized"] = (
        df["Language"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    english = df[df["language_normalized"] == "en"].copy()

    print(f"English records found: {len(english)}")

    # Combine subject and body
    subject = english["Subject"].fillna("").astype(str)
    body = english["Body"].fillna("").astype(str)

    english["text"] = (subject + " " + body).str.strip()
    english["label"] = english["type"].apply(map_label)
    english["normalized_text"] = english["text"].apply(normalize_text)

    before = len(english)

    english = english[
        (english["normalized_text"] != "") &
        (english["label"].notna())
    ].copy()

    invalid_removed = before - len(english)

    # Remove conflicting labels inside Dataset C
    label_counts = english.groupby("normalized_text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index

    conflict_removed = english["normalized_text"].isin(conflicting_texts).sum()

    english = english[
        ~english["normalized_text"].isin(conflicting_texts)
    ].copy()

    # Remove duplicates inside Dataset C
    before_duplicates = len(english)

    english = english.drop_duplicates(
        subset=["normalized_text"],
        keep="first"
    )

    duplicates_removed = before_duplicates - len(english)

    # Remove exact overlap with all usable Dataset A messages
    dataset_a_texts = set(dataset_a["normalized_text"])

    overlap_mask = english["normalized_text"].isin(dataset_a_texts)
    overlap_removed = overlap_mask.sum()

    english = english[~overlap_mask].copy()

    english = english[["text", "label", "normalized_text"]].copy()
    english["source"] = "C_EPHISHGEN"

    print(f"Invalid records removed: {invalid_removed}")
    print(f"Conflicting-label records removed: {conflict_removed}")
    print(f"Internal duplicates removed: {duplicates_removed}")
    print(f"Exact overlap with Dataset A removed: {overlap_removed}")
    print(f"External test records retained: {len(english)}")

    print("\nDataset C labels:")
    print(english["label"].value_counts().to_string())

    return english


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PHISHGUARD AI - TRAINING DATA PREPARATION")
    print("=" * 65)

    dataset_a = load_dataset_a()

    # Ensure Dataset A has both classes
    if dataset_a["label"].nunique() != 2:
        raise ValueError(
            "Dataset A must contain both LEGITIMATE and PHISHING."
        )

    # 80% train, 20% temporary
    train_df, temporary_df = train_test_split(
        dataset_a,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=dataset_a["label"]
    )

    # Split temporary data equally into validation and internal test
    validation_df, internal_test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_df["label"]
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    internal_test_df = internal_test_df.copy()

    train_df["split"] = "TRAIN"
    validation_df["split"] = "VALIDATION"
    internal_test_df["split"] = "INTERNAL_TEST"

    print("\n" + "=" * 65)
    print("DATASET A - CHRONOLOGICAL-FREE STRATIFIED SPLIT")
    print("=" * 65)

    for name, part in [
        ("TRAIN", train_df),
        ("VALIDATION", validation_df),
        ("INTERNAL TEST", internal_test_df)
    ]:
        print(f"\n{name}")
        print(part["label"].value_counts().to_string())
        print(f"TOTAL: {len(part)}")

        if part["label"].nunique() != 2:
            raise ValueError(f"{name} does not contain both classes.")

    # Load independent synthetic external test set
    external_df = load_dataset_c(dataset_a)
    external_df["split"] = "EXTERNAL_TEST"

    if len(external_df) == 0 or external_df["label"].nunique() != 2:
        raise ValueError(
            "Dataset C external test is empty or does not contain both classes. "
            "Output file was not replaced."
        )

    # Combine all splits
    final_df = pd.concat(
        [
            train_df,
            validation_df,
            internal_test_df,
            external_df
        ],
        ignore_index=True
    )

    final_df = final_df[
        ["text", "label", "source", "split"]
    ]

    # Final validation before saving
    expected_splits = {
        "TRAIN",
        "VALIDATION",
        "INTERNAL_TEST",
        "EXTERNAL_TEST"
    }

    if set(final_df["split"].unique()) != expected_splits:
        raise ValueError("One or more expected splits are missing.")

    if final_df[["text", "label", "source", "split"]].isna().any().any():
        raise ValueError("Missing values detected in final dataset.")

    # Save to temporary file first, then replace the previous output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(TEMP_OUTPUT, index=False, encoding="utf-8")
    TEMP_OUTPUT.replace(OUTPUT)

    print("\n" + "=" * 65)
    print("FINAL DATASET SUMMARY")
    print("=" * 65)

    print(f"Total records: {len(final_df)}")
    print("\nRecords by split:")
    print(final_df["split"].value_counts().to_string())

    print("\nRecords by source:")
    print(final_df["source"].value_counts().to_string())

    print("\nLabels by split:")
    print(pd.crosstab(final_df["split"], final_df["label"]).to_string())

    print(f"\nSaved successfully to:\n{OUTPUT}")
    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()
