
from pathlib import Path
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports"

BASELINE_FILE = REPORT_DIR / "baseline_metrics.json"
STANDARD_FILE = REPORT_DIR / "distilbert_metrics.json"
PCR_FILE = REPORT_DIR / "pcr_metrics.json"

OUTPUT_CSV = REPORT_DIR / "model_comparison.csv"
OUTPUT_JSON = REPORT_DIR / "model_comparison.json"
OUTPUT_MD = REPORT_DIR / "model_comparison.md"
OUTPUT_TEX = REPORT_DIR / "model_comparison.tex"


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "fpr",
    "fnr",
]


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing report: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_value(item, *keys, default=None):
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]

    return default


def normalize_result(item, model_name, dataset):
    row = {
        "model": model_name,
        "dataset": dataset,
        "samples": get_value(
            item, "samples", "records"
        ),
        "threshold": get_value(item, "threshold"),
    }

    row["accuracy"] = get_value(item, "accuracy")
    row["precision"] = get_value(item, "precision")
    row["recall"] = get_value(item, "recall")
    row["f1"] = get_value(item, "f1")
    row["pr_auc"] = get_value(item, "pr_auc")

    row["fpr"] = get_value(
        item, "fpr", "false_positive_rate"
    )

    row["fnr"] = get_value(
        item, "fnr", "false_negative_rate"
    )

    row["tn"] = get_value(
        item, "tn", "true_negatives"
    )

    row["fp"] = get_value(
        item, "fp", "false_positives"
    )

    row["fn"] = get_value(
        item, "fn", "false_negatives"
    )

    row["tp"] = get_value(
        item, "tp", "true_positives"
    )

    row["note"] = item.get("note", "")

    return row


def safe_float(value):
    if value is None:
        return None

    return float(value)


# ============================================================
# LOAD REPORTS
# ============================================================

def main():
    print("=" * 65)
    print("PhishGuard-AI | Model Comparison")
    print("=" * 65)

    baseline = load_json(BASELINE_FILE)
    standard = load_json(STANDARD_FILE)
    pcr = load_json(PCR_FILE)

    rows = []

    # --------------------------------------------------------
    # 1. TF-IDF + Logistic Regression
    # --------------------------------------------------------

    for item in baseline.get("evaluation", []):
        dataset = item.get("dataset", "UNKNOWN")

        rows.append(
            normalize_result(
                item,
                "TF-IDF + Logistic Regression",
                dataset,
            )
        )

    # --------------------------------------------------------
    # 2. Standard DistilBERT
    # --------------------------------------------------------

    for item in standard.get("results", []):
        dataset = item.get(
            "dataset",
            item.get("split", "UNKNOWN"),
        )

        rows.append(
            normalize_result(
                item,
                "Standard DistilBERT",
                dataset,
            )
        )

    # --------------------------------------------------------
    # 3. PCR-DistilBERT
    # --------------------------------------------------------

    for item in pcr.get("results", []):
        dataset = item.get(
            "dataset",
            item.get("split", "UNKNOWN"),
        )

        rows.append(
            normalize_result(
                item,
                "PCR-DistilBERT",
                dataset,
            )
        )

    # --------------------------------------------------------
    # 4. Standard DistilBERT on paraphrase test
    # --------------------------------------------------------

    standard_para = pcr.get(
        "standard_distilbert_paraphrase_test"
    )

    if standard_para:
        rows.append(
            normalize_result(
                standard_para,
                "Standard DistilBERT",
                "PARAPHRASE_TEST",
            )
        )

    # --------------------------------------------------------
    # BUILD DATAFRAME
    # --------------------------------------------------------

    if not rows:
        raise ValueError("No evaluation results found.")

    df = pd.DataFrame(rows)

    columns = [
        "model",
        "dataset",
        "samples",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "fpr",
        "fnr",
        "tn",
        "fp",
        "fn",
        "tp",
        "note",
    ]

    df = df.reindex(columns=columns)

    # Stable ordering
    dataset_order = [
        "INTERNAL_TEST",
        "EXTERNAL_TEST",
        "PARAPHRASE_TEST",
        "STANDARD_DISTILBERT_PARAPHRASE_TEST",
        "VALIDATION",
    ]

    df["dataset_order"] = df["dataset"].map(
        {
            name: index
            for index, name in enumerate(dataset_order)
        }
    ).fillna(999)

    df = df.sort_values(
        ["dataset_order", "model"]
    ).drop(columns=["dataset_order"])

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    json_records = df.astype(object).where(
        pd.notna(df),
        None,
    ).to_dict(orient="records")

    metadata = {
        "project": "PhishGuard-AI",
        "description": (
            "Unified comparison of TF-IDF Logistic Regression, "
            "Standard DistilBERT, and PCR-DistilBERT."
        ),
        "important_notes": [
            (
                "Internal and external test results are reported "
                "separately."
            ),
            (
                "PARAPHRASE_TEST contains 45 held-out automatically "
                "generated candidates and was not fully human-reviewed."
            ),
            (
                "Baseline and Standard DistilBERT do not have "
                "comparable paraphrase evaluation results in their "
                "original training reports; Standard DistilBERT "
                "paraphrase evaluation is taken from pcr_metrics.json."
            ),
            (
                "Validation metrics are not test metrics and should "
                "not be presented as final test performance."
            ),
        ],
        "results": json_records,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # MARKDOWN TABLE
    # --------------------------------------------------------

    md_columns = [
        "model",
        "dataset",
        "samples",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "fpr",
        "fnr",
    ]

    md_df = df[md_columns].copy()

    for column in METRICS:
        md_df[column] = md_df[column].apply(
            lambda value: (
                f"{value:.4f}"
                if pd.notna(value)
                else "N/A"
            )
        )

    markdown = [
        "# PhishGuard-AI Model Comparison",
        "",
        "Metrics are reported separately for each evaluation split.",
        "",
        md_df.to_markdown(index=False),
        "",
        "## Experimental notes",
        "",
        "- Internal and external test results are separate.",
        "- Validation results must not be presented as test results.",
        "- The paraphrase test contains 45 held-out automatically generated candidates.",
        "- These candidates were not fully human-reviewed.",
        "- Both PCR and Standard DistilBERT achieved the same paraphrase-test F1 in the reported run.",
        "- No claim of PCR superiority on paraphrases is supported by equal F1 scores.",
        "",
    ]

    OUTPUT_MD.write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # LATEX TABLE
    # --------------------------------------------------------

    latex_df = df[
        [
            "model",
            "dataset",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "pr_auc",
        ]
    ].copy()

    latex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Performance comparison of phishing detection models.}",
        r"\label{tab:model_comparison}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\hline",
        (
            r"Model & Dataset & Accuracy & Precision & Recall "
            r"& F1 & PR-AUC \\"
        ),
        r"\hline",
    ]

    for _, row in latex_df.iterrows():
        values = []

        for column in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "pr_auc",
        ]:
            value = row[column]

            if pd.isna(value):
                values.append("--")
            else:
                values.append(f"{float(value):.4f}")

        model_name = str(row["model"]).replace(
            "&", r"\&"
        )

        dataset_name = str(row["dataset"]).replace(
            "_", r"\_"
        )

        latex_lines.append(
            f"{model_name} & {dataset_name} & "
            + " & ".join(values)
            + r" \\"
        )

    latex_lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    OUTPUT_TEX.write_text(
        "\n".join(latex_lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print("\nComparison table:")
    print(
        df[
            [
                "model",
                "dataset",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "pr_auc",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")

    for path in [
        OUTPUT_CSV,
        OUTPUT_JSON,
        OUTPUT_MD,
        OUTPUT_TEX,
    ]:
        print(path)

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
