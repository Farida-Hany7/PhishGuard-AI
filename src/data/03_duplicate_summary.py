
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/phishing_email_dataset.csv"

df = pd.read_csv(DATA_PATH)

TEXT = "Email Text"
LABEL = "Email Type"

# Normalize text for analysis
normalized = (
    df[TEXT]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

df["_text"] = normalized
df["_length"] = normalized.str.len()

print("=" * 65)
print("DUPLICATE GROUP SUMMARY")
print("=" * 65)

# 1. Empty and placeholder records
empty_mask = df["_text"].eq("")
placeholder_mask = df["_text"].eq("empty")

print("\n1. INVALID TEXT CANDIDATES")
print(f"Blank records: {empty_mask.sum():,}")
print(f"'empty' placeholder records: {placeholder_mask.sum():,}")

# 2. Duplicate groups
duplicate_groups = (
    df[df["_text"].duplicated(keep=False)]
    .groupby("_text")
    .agg(
        rows=(LABEL, "size"),
        unique_labels=(LABEL, "nunique"),
        labels=(LABEL, lambda x: list(x.unique()))
    )
    .sort_values("rows", ascending=False)
)

print("\n2. TOP 15 DUPLICATE GROUPS")

for text, row in duplicate_groups.head(15).iterrows():
    print("\n" + "-" * 50)
    print(f"Text preview: {text[:100]!r}")
    print(f"Rows: {row['rows']:,}")
    print(f"Labels: {row['labels']}")
    print(f"Conflicting labels: {row['unique_labels'] > 1}")

# 3. Conflicting groups excluding placeholders
conflicts = duplicate_groups[
    (duplicate_groups["unique_labels"] > 1)
]

print("\n3. ALL CONFLICTING GROUPS")
print(f"Total conflicting groups: {len(conflicts):,}")

# 4. Extremely long records
print("\n4. EXTREMELY LONG EMAILS")

for _, row in df.nlargest(10, "_length").iterrows():
    print("-" * 50)
    print(f"Length: {row['_length']:,}")
    print(f"Label: {row[LABEL]}")
    print(f"Starts with: {row[TEXT][:150]!r}")

# 5. Potential duplicate reduction
print("\n5. DEDUPLICATION ESTIMATE")

valid = df[~(empty_mask | placeholder_mask)].copy()

print(f"Original rows: {len(df):,}")
print(f"After removing blank/placeholders: {len(valid):,}")

valid["_text"] = (
    valid[TEXT].astype(str).str.strip().str.lower()
)

conflicting_texts = set(
    valid.groupby("_text")[LABEL].nunique()
    .loc[lambda x: x > 1].index
)

print(
    "Conflicting text groups after placeholder removal:",
    len(conflicting_texts)
)

print("\nInvestigation completed. Original dataset unchanged.")
