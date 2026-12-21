
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "processed" / "pcr_paraphrase_workbook_automatic_v2.csv"
OUTPUT_TRAIN = ROOT / "data" / "processed" / "pcr_train_review.csv"
OUTPUT_TEST = ROOT / "data" / "processed" / "paraphrase_test_review.csv"

df = pd.read_csv(INPUT)

required = [
    "pair_id", "pair_role", "label",
    "original_text", "paraphrase_text",
    "review_status", "review_notes"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

train = df[df["pair_role"] == "PCR_TRAIN"].copy()
test = df[df["pair_role"] == "PARAPHRASE_TEST"].copy()

for part in (train, test):
    part["review_status"] = "NOT_REVIEWED"
    part["review_notes"] = ""

train.to_csv(OUTPUT_TRAIN, index=False, encoding="utf-8-sig")
test.to_csv(OUTPUT_TEST, index=False, encoding="utf-8-sig")

print("PARAPHRASE REVIEW FILES CREATED")
print("--------------------------------")
print(f"Training candidates: {len(train)}")
print(f"Test candidates: {len(test)}")
print(f"Training file: {OUTPUT_TRAIN}")
print(f"Test file: {OUTPUT_TEST}")
print("--------------------------------")
print("No candidate has been approved automatically.")
print("Keep test candidates isolated until final evaluation.")
