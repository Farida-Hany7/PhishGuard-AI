
from pathlib import Path
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "phishing_training_dataset.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "pcr_paraphrase_workbook.csv"

RANDOM_SEED = 42

# PCR training: 120 per class = 240 pairs
TRAIN_PER_CLASS = 120

# Held-out paraphrase evaluation: 30 per class = 60 pairs
TEST_PER_CLASS = 30

# Keep emails manageable for manual paraphrasing.
MIN_TEXT_LENGTH = 150
MAX_TEXT_LENGTH = 2500


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("PCR PARAPHRASE PAIR CREATION")
print("=" * 65)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = {"text", "label", "source", "split"}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

print(f"\nOriginal dataset rows: {len(df):,}")


# ============================================================
# CLEAN AND FILTER
# ============================================================

df = df.copy()

df["text"] = df["text"].fillna("").astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.upper()
df["split"] = df["split"].astype(str).str.strip().str.upper()

df = df[
    df["label"].isin(["LEGITIMATE", "PHISHING"])
].copy()

df["text_length"] = df["text"].str.len()

df = df[
    (df["text_length"] >= MIN_TEXT_LENGTH)
    & (df["text_length"] <= MAX_TEXT_LENGTH)
].copy()

print(
    f"Rows after text-length filtering "
    f"({MIN_TEXT_LENGTH}-{MAX_TEXT_LENGTH} chars): {len(df):,}"
)


# ============================================================
# SELECT BALANCED SAMPLES
# ============================================================

def select_balanced(split_name, samples_per_class, role, prefix):
    selected_parts = []

    split_df = df[df["split"] == split_name]

    print(f"\n{split_name} eligible records:")

    for label in ["LEGITIMATE", "PHISHING"]:

        class_df = split_df[
            split_df["label"] == label
        ]

        print(f"  {label}: {len(class_df):,}")

        if len(class_df) < samples_per_class:
            raise ValueError(
                f"Not enough {label} records in {split_name}. "
                f"Required: {samples_per_class}, "
                f"Available: {len(class_df)}. "
                "Consider increasing MAX_TEXT_LENGTH."
            )

        sampled = class_df.sample(
            n=samples_per_class,
            random_state=RANDOM_SEED
        ).copy()

        sampled["pair_role"] = role

        selected_parts.append(sampled)

    result = pd.concat(
        selected_parts,
        ignore_index=True
    )

    result = result.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    result["pair_id"] = [
        f"{prefix}_{i:04d}"
        for i in range(1, len(result) + 1)
    ]

    return result


# Training paraphrases come ONLY from TRAIN.
train_pairs = select_balanced(
    split_name="TRAIN",
    samples_per_class=TRAIN_PER_CLASS,
    role="PCR_TRAIN",
    prefix="PCRTR"
)

# Evaluation paraphrases come ONLY from INTERNAL_TEST.
# These paraphrases must never be used during training.
test_pairs = select_balanced(
    split_name="INTERNAL_TEST",
    samples_per_class=TEST_PER_CLASS,
    role="PARAPHRASE_TEST",
    prefix="PCRTE"
)


# ============================================================
# COMBINE AND PREPARE WORKBOOK
# ============================================================

selected = pd.concat(
    [train_pairs, test_pairs],
    ignore_index=True
)

selected = selected.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

workbook = pd.DataFrame({
    "pair_id": selected["pair_id"],
    "pair_role": selected["pair_role"],
    "original_split": selected["split"],
    "label": selected["label"],
    "source": selected["source"],
    "original_text": selected["text"],
    "paraphrase_text": "",
    "review_status": "PENDING",
    "review_notes": ""
})

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

workbook.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PCR PAIR SELECTION SUMMARY")
print("=" * 65)

print(f"\nTotal pairs: {len(workbook):,}")

print("\nPairs by role:")
print(
    workbook["pair_role"].value_counts().to_string()
)

print("\nPairs by role and label:")
print(
    pd.crosstab(
        workbook["pair_role"],
        workbook["label"]
    ).to_string()
)

print("\nOriginal split distribution:")
print(
    workbook["original_split"].value_counts().to_string()
)

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nIMPORTANT:")
print("- Fill paraphrase_text with a meaning-preserving rewrite.")
print("- Keep the original label unchanged.")
print("- Set review_status to APPROVED only after checking the rewrite.")
print("- PCR_TRAIN rows are for training.")
print("- PARAPHRASE_TEST rows are reserved for evaluation.")
print("- Never use PARAPHRASE_TEST rows for training.")

print("\nFile created successfully.")
