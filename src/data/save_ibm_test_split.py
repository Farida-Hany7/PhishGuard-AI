
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "raw" / "ibm_phishing_test.csv"

def main():
    print("Loading IBM test split...")

    dataset = load_dataset(
        "jmmrcp/Phishing-IBM-Dataset",
        split="test"
    )

    df = dataset.to_pandas()
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print(f"[SUCCESS] Saved {len(df):,} records")
    print(f"Columns: {list(df.columns)}")
    print(f"File: {OUTPUT}")

if __name__ == "__main__":
    main()
