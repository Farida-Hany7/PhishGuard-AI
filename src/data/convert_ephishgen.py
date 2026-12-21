
from pathlib import Path
import json
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "e_phishgen_dataset.csv"

def main():
    print("=" * 60)
    print("       E-PHISHGEN DATASET RECOVERY")
    print("=" * 60)

    print("\nLocating downloaded JSON file...")

    json_path = hf_hub_download(
        repo_id="pajola/e-phishGen",
        filename="ephishLLM.json",
        repo_type="dataset"
    )

    print("[SUCCESS] JSON file found:")
    print(json_path)

    print("\nReading dataset...")

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        if "data" in data:
            data = data["data"]
        else:
            raise ValueError(
                f"Unexpected JSON structure. Keys: {list(data.keys())}"
            )

    df = pd.DataFrame(data)

    print("\nDataset information:")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[SUCCESS] CSV created:")
    print(OUTPUT_FILE)

    print("\nFirst 5 records:")
    print(df.head().to_string())

    print("\nE-PhishGen recovery completed.")

if __name__ == "__main__":
    main()
 