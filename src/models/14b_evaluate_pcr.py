
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_DATA = ROOT / "data/processed/phishing_training_dataset.csv"
TRAIN_PAIRS = ROOT / "data/processed/pcr_train_review.csv"
TEST_PAIRS = ROOT / "data/processed/paraphrase_test_review.csv"

PCR_MODEL = ROOT / "models/distilbert_pcr"
STANDARD_MODEL = ROOT / "models/distilbert_standard"

REPORT_DIR = ROOT / "reports"

MAX_LENGTH = 128
BATCH_SIZE = 8
DEVICE = torch.device("cpu")

PCR_THRESHOLD = 0.720
STANDARD_THRESHOLD = 0.48

LABEL_MAP = {
    "LEGITIMATE": 0,
    "PHISHING": 1,
}


class TextDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]


def collate_fn(tokenizer):
    def collate(batch):
        texts = [item[0] for item in batch]
        labels = torch.tensor(
            [item[1] for item in batch],
            dtype=torch.long,
        )

        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        return tokens, labels

    return collate


def load_model(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


def predict(model, tokenizer, dataframe):
    dataset = TextDataset(dataframe)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn(tokenizer),
        num_workers=0,
    )

    probabilities = []
    labels = []

    with torch.no_grad():
        for tokens, batch_labels in loader:
            tokens = {
                key: value.to(DEVICE)
                for key, value in tokens.items()
            }

            output = model(**tokens)

            probs = torch.softmax(
                output.logits,
                dim=-1,
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

            labels.extend(batch_labels.numpy().tolist())

    return np.asarray(probabilities), np.asarray(labels)


def calculate_metrics(labels, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "samples": int(len(labels)),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                labels,
                probabilities,
            )
        ),
        "fpr": float(
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "fnr": float(
            fn / (fn + tp) if (fn + tp) else 0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def encode_labels(series):
    values = series.astype(str).str.strip().str.upper()

    unknown = sorted(set(values) - set(LABEL_MAP))

    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    return values.map(LABEL_MAP).astype(int)


def prepare_dataframe(texts, labels):
    return pd.DataFrame({
        "text": list(texts),
        "label_id": list(labels),
    })


def main():
    start = time.time()

    print("=" * 60)
    print("PhishGuard-AI | PCR Evaluation")
    print("=" * 60)

    required = [
        ORIGINAL_DATA,
        TEST_PAIRS,
        PCR_MODEL / "config.json",
        STANDARD_MODEL / "config.json",
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load original dataset
    original = pd.read_csv(ORIGINAL_DATA)

    original["text"] = original["text"].fillna("").astype(str)
    original["split"] = (
        original["split"].astype(str).str.strip().str.upper()
    )
    original["label_id"] = encode_labels(original["label"])

    original = original[
        original["text"].str.strip() != ""
    ].copy()

    # Load held-out paraphrase test pairs
    pairs = pd.read_csv(TEST_PAIRS)

    required_columns = [
        "pair_role",
        "original_split",
        "label",
        "original_text",
        "paraphrase_text",
    ]

    missing = [
        col for col in required_columns
        if col not in pairs.columns
    ]

    if missing:
        raise ValueError(
            f"Missing paraphrase columns: {missing}"
        )

    pairs["pair_role"] = (
        pairs["pair_role"].astype(str).str.strip().str.upper()
    )

    pairs["original_split"] = (
        pairs["original_split"].astype(str).str.strip().str.upper()
    )

    pairs = pairs[
        pairs["pair_role"] == "PARAPHRASE_TEST"
    ].copy()

    pairs["original_text"] = (
        pairs["original_text"].fillna("").astype(str)
    )

    pairs["paraphrase_text"] = (
        pairs["paraphrase_text"].fillna("").astype(str)
    )

    pairs = pairs[
        (pairs["original_text"].str.strip() != "")
        & (pairs["paraphrase_text"].str.strip() != "")
    ].copy()

    if pairs["original_split"].isin(
        ["TRAIN", "VALIDATION"]
    ).any():
        raise ValueError(
            "Held-out paraphrase test contains TRAIN/VALIDATION rows."
        )

    pairs["label_id"] = encode_labels(pairs["label"])

    print("Held-out paraphrase samples:", len(pairs))

    # Load models
    print("\nLoading PCR model...")
    pcr_model, pcr_tokenizer = load_model(PCR_MODEL)

    print("Loading Standard DistilBERT...")
    standard_model, standard_tokenizer = load_model(
        STANDARD_MODEL
    )

    results = []

    # Evaluate PCR on original validation and test splits
    print("\nEvaluating PCR on original dataset...")

    for split in [
        "VALIDATION",
        "INTERNAL_TEST",
        "EXTERNAL_TEST",
    ]:
        subset = original[
            original["split"] == split
        ].copy()

        if subset.empty:
            print("Skipped empty split:", split)
            continue

        probs, labels = predict(
            pcr_model,
            pcr_tokenizer,
            prepare_dataframe(
                subset["text"],
                subset["label_id"],
            ),
        )

        metrics = calculate_metrics(
            labels,
            probs,
            PCR_THRESHOLD,
        )

        metrics["dataset"] = split
        results.append(metrics)

        print(
            f"{split}: F1={metrics['f1']:.4f} "
            f"| PR-AUC={metrics['pr_auc']:.4f}"
        )

    # Prepare paraphrase evaluation data
    paraphrase_df = prepare_dataframe(
        pairs["paraphrase_text"],
        pairs["label_id"],
    )

    # PCR paraphrase evaluation
    print("\nEvaluating PCR on held-out paraphrases...")

    pcr_probs, pcr_labels = predict(
        pcr_model,
        pcr_tokenizer,
        paraphrase_df,
    )

    pcr_para_metrics = calculate_metrics(
        pcr_labels,
        pcr_probs,
        PCR_THRESHOLD,
    )

    pcr_para_metrics["dataset"] = "PARAPHRASE_TEST"
    pcr_para_metrics["note"] = (
        "Held-out automatically generated candidates; "
        "not fully human-reviewed."
    )

    results.append(pcr_para_metrics)

    # Standard DistilBERT paraphrase evaluation
    print("\nEvaluating Standard DistilBERT on same paraphrases...")

    standard_probs, standard_labels = predict(
        standard_model,
        standard_tokenizer,
        paraphrase_df,
    )

    standard_para_metrics = calculate_metrics(
        standard_labels,
        standard_probs,
        STANDARD_THRESHOLD,
    )

    standard_para_metrics["dataset"] = (
        "STANDARD_DISTILBERT_PARAPHRASE_TEST"
    )

    standard_para_metrics["note"] = (
        "Same held-out automatically generated candidates."
    )

    print(
        "\nPCR paraphrase F1:",
        round(pcr_para_metrics["f1"], 4),
    )

    print(
        "Standard paraphrase F1:",
        round(standard_para_metrics["f1"], 4),
    )

    # Save JSON
    report = {
        "project": "PhishGuard-AI",
        "model": "PCR-DistilBERT",
        "training_configuration": {
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 1e-5,
            "max_length": MAX_LENGTH,
            "consistency_weight": 0.5,
            "device": "cpu",
            "frozen_transformer_layers": 4,
            "trainable_transformer_layers": 2,
        },
        "training_time_seconds": 179.4,
        "model_size_mb": 256.11,
        "selected_validation_threshold": PCR_THRESHOLD,
        "paraphrase_test_samples": int(len(pairs)),
        "paraphrase_review_limitation": (
            "Paraphrase candidates were automatically generated "
            "and were not fully human-reviewed."
        ),
        "results": results,
        "standard_distilbert_paraphrase_test": (
            standard_para_metrics
        ),
    }

    json_path = REPORT_DIR / "pcr_metrics.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Save CSV
    csv_rows = results + [standard_para_metrics]

    csv_path = REPORT_DIR / "pcr_metrics.csv"

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False,
    )

    print("\nReports saved:")
    print(json_path)
    print(csv_path)

    print(
        f"\nEvaluation completed in "
        f"{(time.time() - start) / 60:.2f} minutes."
    )


if __name__ == "__main__":
    main()
