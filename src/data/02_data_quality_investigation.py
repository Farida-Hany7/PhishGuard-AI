
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data/raw/phishing_email_dataset.csv"

df = pd.read_csv(DATASET_PATH)

TEXT = "Email Text"
LABEL = "Email Type"

# Normalize text for investigation only
normalized = (
    df[TEXT]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

df["_normalized_text"] = normalized
df["_text_length"] = normalized.str.len()

print("=" * 65)
print("DATA QUALITY INVESTIGATION")
print("=" * 65)

# 1. Duplicate text groups
duplicate_mask = df["_normalized_text"].duplicated(keep=False)
duplicate_groups = df[duplicate_mask]

print("\n1. DUPLICATE TEXT ANALYSIS")
print(f"Rows belonging to duplicate groups: {len(duplicate_groups):,}")

if len(duplicate_groups):
    group_labels = (
        duplicate_groups.groupby("_normalized_text")[LABEL]
        .nunique()
    )

    conflicting_groups = group_labels[group_labels > 1]

    print(f"Duplicate text groups: {len(group_labels):,}")
    print(f"Groups with conflicting labels: {len(conflicting_groups):,}")

    if len(conflicting_groups):
        print("\nExamples of conflicting labels:")

        for text, _ in conflicting_groups.head(5).items():
            examples = duplicate_groups[
                duplicate_groups["_normalized_text"] == text
            ]

            print("\nLabels:", examples[LABEL].tolist())
            print("Text:", text[:300])

# 2. Longest emails
print("\n2. LONGEST EMAILS")

longest = df.nlargest(10, "_text_length")

for index, row in longest.iterrows():
    print("\n" + "-" * 50)
    print(f"Row index: {index}")
    print(f"Length: {row['_text_length']:,}")
    print(f"Label: {row[LABEL]}")
    print("Preview:")
    print(str(row[TEXT])[:500])

# 3. Empty emails
print("\n3. EMPTY EMAILS")

empty_mask = normalized.eq("")
print(f"Empty or whitespace-only emails: {empty_mask.sum():,}")

# 4. Length distribution
print("\n4. LENGTH DISTRIBUTION")

bins = [0, 100, 500, 1000, 2000, 5000, 10000, float("inf")]
labels = [
    "0-100", "101-500", "501-1000",
    "1001-2000", "2001-5000",
    "5001-10000", "10000+"
]

length_groups = pd.cut(
    df["_text_length"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(length_groups.value_counts(sort=False).to_string())

print("\nInvestigation completed.")
print("Original CSV was not modified.")
