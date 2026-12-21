
from pathlib import Path
import json
import pandas as pd
from datasets import load_dataset

# Project root
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "IBM": {
        "repo_id": "jmmrcp/Phishing-IBM-Dataset",
        "output": RAW_DIR / "ibm_phishing_dataset.csv",
    },
    "E_PHISHGEN": {
        "repo_id": "pajola/e-phishGen",
        "output": RAW_DIR / "e_phishgen_dataset.csv",
    },
}


def download_dataset(name, config):
    print("\n" + "=" * 65)
    print(f"Downloading: {name}")
    print(f"Repository: {config['repo_id']}")
    print("=" * 65)

    output_path = config["output"]

    if output_path.exists():
        print(f"[SKIP] File already exists: {output_path.name}")
        print("Delete it manually if you want to download it again.")
        return

    dataset = load_dataset(
        config["repo_id"],
        split="train"
    )

    df = dataset.to_pandas()

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SUCCESS] Download completed")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    print(f"Saved to: {output_path}")


def main():
    report = {}

    print("=" * 65)
    print("       PHISHGUARD - DATASET DOWNLOAD")
    print("=" * 65)

    for name, config in DATASETS.items():
        try:
            download_dataset(name, config)

            if config["output"].exists():
                df = pd.read_csv(config["output"])

                report[name] = {
                    "repository": config["repo_id"],
                    "file": str(config["output"].relative_to(ROOT)),
                    "rows": len(df),
                    "columns": list(df.columns),
                    "status": "available"
                }

        except Exception as error:
            print(f"\n[ERROR] Could not download {name}")
            print(str(error))

            report[name] = {
                "repository": config["repo_id"],
                "status": "failed",
                "error": str(error)
            }

    report_path = RAW_DIR / "additional_datasets_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("DOWNLOAD SUMMARY")
    print("=" * 65)

    for name, result in report.items():
        print(f"{name}: {result['status']}")

    print(f"\nReport saved to: {report_path}")
    print("Dataset download process finished.")


if __name__ == "__main__":
    main()
