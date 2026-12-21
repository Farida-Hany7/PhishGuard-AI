
from pathlib import Path
import json
import time
import random
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PAIRS_PATH = ROOT / "data/processed/pcr_train_review.csv"
TEST_PAIRS_PATH = ROOT / "data/processed/paraphrase_test_review.csv"
ORIGINAL_DATA_PATH = ROOT / "data/processed/phishing_training_dataset.csv"

BASE_MODEL_DIR = ROOT / "models/distilbert_standard"
MODEL_DIR = ROOT / "models/distilbert_pcr"

REPORT_DIR = ROOT / "reports"

MAX_LENGTH = 128
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8

EPOCHS = 2
LEARNING_RATE = 1e-5
CONSISTENCY_WEIGHT = 0.5

RANDOM_SEED = 42
DEVICE = torch.device("cpu")

LABEL_MAP = {
    "LEGITIMATE": 0,
    "PHISHING": 1,
}

THRESHOLDS = np.arange(0.10, 0.901, 0.005)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_files():
    required = [
        TRAIN_PAIRS_PATH,
        TEST_PAIRS_PATH,
        ORIGINAL_DATA_PATH,
        BASE_MODEL_DIR / "config.json",
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required files or model files are missing:\n"
            + "\n".join(missing)
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def encode_labels(values):
    result = []

    for value in values:
        key = str(value).strip().upper()

        if key not in LABEL_MAP:
            raise ValueError(f"Unknown label: {value}")

        result.append(LABEL_MAP[key])

    return np.asarray(result, dtype=np.int64)


# ============================================================
# LOAD PARAPHRASE PAIRS
# ============================================================

def load_pair_data(path, expected_role):
    df = pd.read_csv(path)

    required_columns = [
        "pair_id",
        "pair_role",
        "original_split",
        "label",
        "original_text",
        "paraphrase_text",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    df = df.copy()

    df["pair_role"] = (
        df["pair_role"].astype(str).str.strip().str.upper()
    )

    df["original_split"] = (
        df["original_split"].astype(str).str.strip().str.upper()
    )

    df = df[df["pair_role"] == expected_role].copy()

    if df.empty:
        raise ValueError(
            f"No rows found for pair_role={expected_role} "
            f"in {path.name}"
        )

    df["original_text"] = (
        df["original_text"].fillna("").astype(str)
    )

    df["paraphrase_text"] = (
        df["paraphrase_text"].fillna("").astype(str)
    )

    df = df[
        (df["original_text"].str.strip() != "")
        & (df["paraphrase_text"].str.strip() != "")
    ].copy()

    if df.empty:
        raise ValueError(
            f"No usable text pairs found in {path.name}"
        )

    # PCR training pairs must come only from TRAIN.
    if expected_role == "PCR_TRAIN":
        if not (df["original_split"] == "TRAIN").all():
            raise ValueError(
                "PCR training pairs must originate from TRAIN split."
            )

    # Held-out paraphrase test pairs must not originate
    # from TRAIN or VALIDATION.
    elif expected_role == "PARAPHRASE_TEST":
        if df["original_split"].isin(
            ["TRAIN", "VALIDATION"]
        ).any():
            raise ValueError(
                "Paraphrase test pairs must not originate "
                "from TRAIN or VALIDATION."
            )

    df["label_id"] = encode_labels(df["label"])

    print(
        f"{path.name}: {len(df)} usable pairs "
        f"for {expected_role}"
    )

    return df.reset_index(drop=True)


# ============================================================
# LOAD ORIGINAL DATASET
# ============================================================

def load_original_data():
    df = pd.read_csv(ORIGINAL_DATA_PATH)

    required_columns = ["text", "label", "split"]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in original dataset: {missing}"
        )

    df = df.copy()

    df["text"] = df["text"].fillna("").astype(str)
    df["split"] = (
        df["split"].astype(str).str.strip().str.upper()
    )

    df = df[df["text"].str.strip() != ""].copy()
    df["label_id"] = encode_labels(df["label"])

    return df.reset_index(drop=True)


# ============================================================
# DATASET
# ============================================================

class TextPairDataset(Dataset):

    def __init__(self, dataframe):
        self.original_texts = (
            dataframe["original_text"].tolist()
        )

        self.paraphrase_texts = (
            dataframe["paraphrase_text"].tolist()
        )

        self.labels = dataframe["label_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "original_text": self.original_texts[index],
            "paraphrase_text": self.paraphrase_texts[index],
            "label": self.labels[index],
        }


class SingleTextDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "text": self.texts[index],
            "label": self.labels[index],
        }


# ============================================================
# TOKENIZATION
# ============================================================

def make_pair_collate(tokenizer):

    def collate(batch):
        original_texts = [
            item["original_text"] for item in batch
        ]

        paraphrase_texts = [
            item["paraphrase_text"] for item in batch
        ]

        labels = torch.tensor(
            [item["label"] for item in batch],
            dtype=torch.long,
        )

        original_tokens = tokenizer(
            original_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        paraphrase_tokens = tokenizer(
            paraphrase_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        return original_tokens, paraphrase_tokens, labels

    return collate


def make_single_collate(tokenizer):

    def collate(batch):
        texts = [item["text"] for item in batch]

        labels = torch.tensor(
            [item["label"] for item in batch],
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


# ============================================================
# MODEL UTILITIES
# ============================================================

def move_tokens_to_device(tokens):
    return {
        key: value.to(DEVICE)
        for key, value in tokens.items()
    }


def freeze_first_four_layers(model):
    """
    Freeze the first four DistilBERT transformer layers.
    Keep the final two layers and classification head trainable.
    """

    for parameter in model.distilbert.embeddings.parameters():
        parameter.requires_grad = False

    transformer_layers = model.distilbert.transformer.layer

    for layer_index, layer in enumerate(transformer_layers):
        trainable = layer_index >= 4

        for parameter in layer.parameters():
            parameter.requires_grad = trainable

    for parameter in model.pre_classifier.parameters():
        parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def get_trainable_parameters(model):
    return [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]


# ============================================================
# JENSEN-SHANNON CONSISTENCY LOSS
# ============================================================

def consistency_loss(logits_original, logits_paraphrase):
    """
    Symmetric Jensen-Shannon divergence between
    predictions for original and paraphrased text.
    """

    p = F.softmax(logits_original, dim=-1)
    q = F.softmax(logits_paraphrase, dim=-1)

    midpoint = (p + q) / 2.0

    log_p = torch.log(p.clamp(min=1e-8))
    log_q = torch.log(q.clamp(min=1e-8))
    log_midpoint = torch.log(midpoint.clamp(min=1e-8))

    kl_p = torch.sum(
        p * (log_p - log_midpoint),
        dim=-1,
    ).mean()

    kl_q = torch.sum(
        q * (log_q - log_midpoint),
        dim=-1,
    ).mean()

    return (kl_p + kl_q) / 2.0


# ============================================================
# TRAINING
# ============================================================

def train_model(model, tokenizer, train_df):
    dataset = TextPairDataset(train_df)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=make_pair_collate(tokenizer),
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        get_trainable_parameters(model),
        lr=LEARNING_RATE,
    )

    model.to(DEVICE)

    start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        total_supervised_loss = 0.0
        total_consistency_loss = 0.0

        for step, batch in enumerate(loader, start=1):
            original_tokens, paraphrase_tokens, labels = batch

            original_tokens = move_tokens_to_device(
                original_tokens
            )

            paraphrase_tokens = move_tokens_to_device(
                paraphrase_tokens
            )

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            original_output = model(
                **original_tokens,
                labels=labels,
            )

            paraphrase_output = model(
                **paraphrase_tokens,
                labels=labels,
            )

            supervised = (
                original_output.loss
                + paraphrase_output.loss
            ) / 2.0

            consistency = consistency_loss(
                original_output.logits,
                paraphrase_output.logits,
            )

            loss = (
                supervised
                + CONSISTENCY_WEIGHT * consistency
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                get_trainable_parameters(model),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item()
            total_supervised_loss += supervised.item()
            total_consistency_loss += consistency.item()

            if step % 100 == 0 or step == len(loader):
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"| Batch {step}/{len(loader)} "
                    f"| Loss {loss.item():.4f}"
                )

        batches = max(len(loader), 1)

        print(
            f"\nEpoch {epoch + 1} completed"
            f"\nTotal loss: {total_loss / batches:.4f}"
            f"\nSupervised loss: "
            f"{total_supervised_loss / batches:.4f}"
            f"\nConsistency loss: "
            f"{total_consistency_loss / batches:.4f}\n"
        )

    training_seconds = time.time() - start_time

    return training_seconds


# ============================================================
# PREDICTION
# ============================================================

def predict_probabilities(
    model,
    tokenizer,
    dataframe,
    batch_size=EVAL_BATCH_SIZE,
):
    if dataframe.empty:
        return np.asarray([]), np.asarray([])

    dataset = SingleTextDataset(dataframe)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_single_collate(tokenizer),
        num_workers=0,
    )

    model.eval()

    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for tokens, labels in loader:
            tokens = move_tokens_to_device(tokens)

            output = model(**tokens)

            probabilities = F.softmax(
                output.logits,
                dim=-1,
            )[:, 1]

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            all_labels.extend(
                labels.numpy().tolist()
            )

    return (
        np.asarray(all_probabilities),
        np.asarray(all_labels),
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    if len(y_true) == 0:
        raise ValueError("Cannot calculate metrics for an empty dataset.")

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(y_true, predictions)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# VALIDATION THRESHOLD
# ============================================================

def select_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in THRESHOLDS:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    print(
        f"Selected validation threshold: "
        f"{best_threshold:.3f}"
    )

    print(
        f"Validation F1 at selected threshold: "
        f"{best_f1:.4f}"
    )

    return best_threshold


# ============================================================
# EVALUATE A NAMED SPLIT
# ============================================================

def evaluate_split(
    model,
    tokenizer,
    dataframe,
    split_name,
    threshold,
):
    split_df = dataframe[
        dataframe["split"] == split_name
    ].copy()

    if split_df.empty:
        print(f"WARNING: Split {split_name} is empty. Skipped.")
        return None

    probabilities, labels = predict_probabilities(
        model,
        tokenizer,
        split_df,
    )

    metrics = calculate_metrics(
        labels,
        probabilities,
        threshold,
    )

    metrics["dataset"] = split_name

    print(
        f"{split_name}: "
        f"F1={metrics['f1']:.4f}, "
        f"PR-AUC={metrics['pr_auc']:.4f}, "
        f"Recall={metrics['recall']:.4f}"
    )

    return metrics


# ============================================================
# MODEL SIZE
# ============================================================

def get_model_size_mb(model_directory):
    total_bytes = sum(
        file.stat().st_size
        for file in model_directory.rglob("*")
        if file.is_file()
    )

    return total_bytes / (1024 * 1024)


# ============================================================
# MAIN
# ============================================================

def main():
    set_seed(RANDOM_SEED)

    print("=" * 65)
    print("PhishGuard-AI | PCR-DistilBERT Training")
    print("=" * 65)

    print("Device:", DEVICE)

    validate_files()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\n[1/8] Loading paraphrase pairs...")

    train_pairs = load_pair_data(
        TRAIN_PAIRS_PATH,
        "PCR_TRAIN",
    )

    test_pairs = load_pair_data(
        TEST_PAIRS_PATH,
        "PARAPHRASE_TEST",
    )

    print("\n[2/8] Loading original dataset...")

    original_df = load_original_data()

    train_df = original_df[
        original_df["split"] == "TRAIN"
    ].copy()

    validation_df = original_df[
        original_df["split"] == "VALIDATION"
    ].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError(
            "Original TRAIN or VALIDATION split is empty."
        )

    print("Original training records:", len(train_df))
    print("Validation records:", len(validation_df))

    # --------------------------------------------------------
    # Tokenizer and model
    # --------------------------------------------------------

    print("\n[3/8] Loading Standard DistilBERT checkpoint...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
    )

    if model.config.num_labels != 2:
        raise ValueError(
            "Expected a binary classification model."
        )

    freeze_first_four_layers(model)

    trainable_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", trainable_count)

    # --------------------------------------------------------
    # PCR training
    # --------------------------------------------------------

    print("\n[4/8] Training PCR-DistilBERT...")

    training_seconds = train_model(
        model,
        tokenizer,
        train_pairs,
    )

    print(
        f"Training completed in "
        f"{training_seconds / 60:.2f} minutes"
    )

    # --------------------------------------------------------
    # Save PCR model
    # --------------------------------------------------------

    print("\n[5/8] Saving PCR model...")

    model.save_pretrained(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    model_size_mb = get_model_size_mb(MODEL_DIR)

    print("Saved model:", MODEL_DIR)
    print(f"Model size: {model_size_mb:.2f} MB")

    # --------------------------------------------------------
    # Select threshold using VALIDATION only
    # --------------------------------------------------------

    print("\n[6/8] Selecting threshold on VALIDATION...")

    validation_probabilities, validation_labels = (
        predict_probabilities(
            model,
            tokenizer,
            validation_df,
        )
    )

    threshold = select_threshold(
        validation_labels,
        validation_probabilities,
    )

    # --------------------------------------------------------
    # Evaluate original splits
    # --------------------------------------------------------

    print("\n[7/8] Evaluating original test splits...")

    results = []

    for split_name in [
        "VALIDATION",
        "INTERNAL_TEST",
        "EXTERNAL_TEST",
    ]:
        metrics = evaluate_split(
            model,
            tokenizer,
            original_df,
            split_name,
            threshold,
        )

        if metrics is not None:
            results.append(metrics)

    # --------------------------------------------------------
    # Evaluate held-out paraphrase test set
    # --------------------------------------------------------

    print("\n[8/8] Evaluating held-out paraphrase test...")

    paraphrase_eval_df = pd.DataFrame({
        "text": test_pairs["paraphrase_text"].tolist(),
        "label_id": test_pairs["label_id"].tolist(),
    })

    pcr_probabilities, pcr_labels = predict_probabilities(
        model,
        tokenizer,
        paraphrase_eval_df.rename(
            columns={"label_id": "label_id"}
        ).assign(
            label=paraphrase_eval_df["label_id"].map(
                {0: "LEGITIMATE", 1: "PHISHING"}
            ),
            split="PARAPHRASE_TEST",
        ).rename(columns={"label_id": "unused_label_id"}),
    )

    pcr_paraphrase_metrics = calculate_metrics(
        pcr_labels,
        pcr_probabilities,
        threshold,
    )

    pcr_paraphrase_metrics["dataset"] = (
        "PARAPHRASE_TEST"
    )

    pcr_paraphrase_metrics["note"] = (
        "Held-out automatically generated paraphrase candidates; "
        "not fully human-reviewed."
    )

    results.append(pcr_paraphrase_metrics)

    # --------------------------------------------------------
    # Compare Standard DistilBERT on same paraphrase test
    # --------------------------------------------------------

    print(
        "\nEvaluating Standard DistilBERT on "
        "the same held-out paraphrase set..."
    )

    standard_model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(BASE_MODEL_DIR),
            local_files_only=True,
        )
    )

    standard_model.to(DEVICE)

    standard_probabilities, standard_labels = (
        predict_probabilities(
            standard_model,
            tokenizer,
            pd.DataFrame({
                "text": test_pairs["paraphrase_text"].tolist(),
                "label_id": test_pairs["label_id"].tolist(),
                "label": test_pairs["label"].tolist(),
            }).assign(
                split="PARAPHRASE_TEST"
            ).rename(
                columns={"label_id": "unused_label_id"}
            ).assign(
                label_id=test_pairs["label_id"].tolist()
            ).pipe(
                lambda frame: frame.rename(
                    columns={"label_id": "label_id"}
                )
            ).rename(
                columns={"label_id": "label_id"}
            ).assign(
                text=test_pairs["paraphrase_text"].tolist()
            ).rename(
                columns={"label_id": "label_id"}
            ).assign(
                label=test_pairs["label"].tolist()
            ).rename(
                columns={"label_id": "label_id"}
            ).assign(
                split="PARAPHRASE_TEST"
            ).rename(
                columns={"label_id": "label_id"}
            ).pipe(
                lambda frame: frame.rename(
                    columns={"label_id": "label_id"}
                )
            ).rename(
                columns={"label_id": "label_id"}
            ).assign(
                label_id=test_pairs["label_id"].tolist()
            ).rename(
                columns={"label_id": "label_id"}
            ).assign(
                text=test_pairs["paraphrase_text"].tolist()
            ).rename(
                columns={"label_id": "label_id"}
            )
        )
    )

    standard_paraphrase_metrics = calculate_metrics(
        standard_labels,
        standard_probabilities,
        0.48,
    )

    standard_paraphrase_metrics["dataset"] = (
        "STANDARD_DISTILBERT_PARAPHRASE_TEST"
    )

    standard_paraphrase_metrics["note"] = (
        "Same held-out automatically generated paraphrase candidates."
    )

    # --------------------------------------------------------
    # Save reports
    # --------------------------------------------------------

    report = {
        "project": "PhishGuard-AI",
        "model": "PCR-DistilBERT",
        "base_model": str(BASE_MODEL_DIR),
        "training_configuration": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
            "consistency_weight": CONSISTENCY_WEIGHT,
            "device": str(DEVICE),
            "frozen_transformer_layers": 4,
            "trainable_transformer_layers": 2,
        },
        "training_data": {
            "pcr_training_pairs": int(len(train_pairs)),
            "original_training_records": int(len(train_df)),
            "validation_records": int(len(validation_df)),
            "held_out_paraphrase_test_pairs": int(len(test_pairs)),
        },
        "training_time_seconds": float(training_seconds),
        "model_size_mb": float(model_size_mb),
        "selected_validation_threshold": float(threshold),
        "paraphrase_review_limitation": (
            "Paraphrase candidates were automatically generated "
            "and were not fully human-reviewed. Results on the "
            "paraphrase test set must be interpreted cautiously."
        ),
        "results": results,
        "standard_distilbert_paraphrase_test": (
            standard_paraphrase_metrics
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

    csv_rows = copy.deepcopy(results)

    csv_rows.append(standard_paraphrase_metrics)

    csv_path = REPORT_DIR / "pcr_metrics.csv"

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PCR-DISTILBERT TRAINING COMPLETED")
    print("=" * 65)

    print("Model directory:", MODEL_DIR)
    print("JSON report:", json_path)
    print("CSV report:", csv_path)

    print("\nPCR Results:")

    for item in results:
        print(
            f"{item['dataset']}: "
            f"Accuracy={item['accuracy']:.4f}, "
            f"Precision={item['precision']:.4f}, "
            f"Recall={item['recall']:.4f}, "
            f"F1={item['f1']:.4f}, "
            f"PR-AUC={item['pr_auc']:.4f}"
        )

    print("\nStandard DistilBERT paraphrase test:")
    print(
        f"F1={standard_paraphrase_metrics['f1']:.4f}, "
        f"PR-AUC={standard_paraphrase_metrics['pr_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
