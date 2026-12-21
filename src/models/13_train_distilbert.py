
from pathlib import Path
import json
import time
import random

import numpy as np

import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/phishing_training_dataset.csv"

MODEL_DIR = ROOT / "models/distilbert_standard"
REPORT_DIR = ROOT / "reports"

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 1
LEARNING_RATE = 2e-5

RANDOM_SEED = 42

# CPU-friendly configuration
DEVICE = torch.device("cpu")
torch.set_num_threads(2)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    print("\nLoading prepared dataset...")

    df = pd.read_csv(DATA_PATH)

    required_columns = {"text", "label", "split"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Prepared dataset is missing required columns.")

    datasets = {}

    for split in [
        "TRAIN",
        "VALIDATION",
        "INTERNAL_TEST",
        "EXTERNAL_TEST"
    ]:

        part = df[df["split"] == split].copy()

        if len(part) == 0:
            raise ValueError(f"{split} dataset is empty.")

        if not part["label"].isin(["LEGITIMATE", "PHISHING"]).all():
            raise ValueError(f"Unexpected labels in {split}.")

        datasets[split] = part.reset_index(drop=True)

        print(f"{split:15} {len(part):,}")

    return datasets


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_dataset(df, tokenizer):

    texts = df["text"].fillna("").astype(str).tolist()

    encoded = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    labels = torch.tensor(
        (df["label"] == "PHISHING").astype(int).values,
        dtype=torch.long
    )

    return TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        labels
    )


# ============================================================
# FREEZE FIRST FOUR TRANSFORMER LAYERS
# ============================================================

def configure_trainable_layers(model):

    # Freeze the complete DistilBERT backbone first
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False

    # Unfreeze the last two Transformer layers
    transformer_layers = model.distilbert.transformer.layer

    for layer in transformer_layers[4:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    # Train classification head
    for parameter in model.pre_classifier.parameters():
        parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nModel parameter configuration:")
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(
        f"Frozen parameters: "
        f"{total_parameters - trainable_parameters:,}"
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_probabilities(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    probabilities = []
    actual_labels = []

    model.eval()

    start_time = time.perf_counter()

    with torch.no_grad():

        for input_ids, attention_mask, labels in loader:

            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(outputs.logits, dim=1)

            probabilities.extend(
                probs[:, 1].cpu().numpy()
            )

            actual_labels.extend(labels.numpy())

    elapsed = time.perf_counter() - start_time

    average_time = (
        elapsed / len(actual_labels) * 1000
    )

    return (
        np.array(actual_labels),
        np.array(probabilities),
        average_time
    )


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities):

    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(0.10, 0.901, 0.005):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    dataset,
    split_name,
    threshold
):

    y_true, probabilities, inference_time = (
        predict_probabilities(model, dataset)
    )

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "split": split_name,
        "records": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "inference_ms_per_email": float(inference_time)
    }

    print("\n" + "=" * 60)
    print(f"{split_name} RESULTS")
    print("=" * 60)

    print(f"Records:       {metrics['records']:,}")
    print(f"Threshold:     {threshold:.4f}")
    print(f"Accuracy:      {metrics['accuracy']:.4f}")
    print(f"Precision:     {metrics['precision']:.4f}")
    print(f"Recall:        {metrics['recall']:.4f}")
    print(f"F1 Score:      {metrics['f1']:.4f}")
    print(f"PR-AUC:        {metrics['pr_auc']:.4f}")
    print(f"FPR:           {metrics['fpr']:.4f}")
    print(f"FNR:           {metrics['fnr']:.4f}")

    print("\nConfusion Matrix:")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    print(
        f"\nAverage inference time: "
        f"{inference_time:.3f} ms/email"
    )

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PHISHGUARD AI - STANDARD DISTILBERT")
    print("=" * 65)

    print("\nDevice:", DEVICE)
    print("Model:", MODEL_NAME)
    print("Maximum sequence length:", MAX_LENGTH)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    datasets = load_data()

    print("\nLoading pretrained tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={
            0: "LEGITIMATE",
            1: "PHISHING"
        },
        label2id={
            "LEGITIMATE": 0,
            "PHISHING": 1
        }
    )

    model.to(DEVICE)

    configure_trainable_layers(model)

    print("\nTokenizing datasets...")

    tokenized = {}

    for split, df in datasets.items():
        print(f"Tokenizing {split}...")
        tokenized[split] = tokenize_dataset(df, tokenizer)

    train_loader = DataLoader(
        tokenized["TRAIN"],
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LEARNING_RATE
    )

    # ========================================================
    # TRAINING
    # ========================================================

    print("\nTraining started...")

    training_start = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):

            input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if step % 250 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / len(train_loader)

        print(
            f"\nEpoch {epoch + 1} completed. "
            f"Average loss: {average_loss:.4f}"
        )

    training_time = (
        time.perf_counter() - training_start
    )

    print("\nTraining completed.")
    print(f"Training time: {training_time / 60:.2f} minutes")

    # ========================================================
    # VALIDATION THRESHOLD
    # ========================================================

    print("\nSelecting threshold using VALIDATION...")

    y_val, val_probs, _ = predict_probabilities(
        model,
        tokenized["VALIDATION"]
    )

    threshold = select_threshold(y_val, val_probs)

    print(f"Selected threshold: {threshold:.4f}")

    # ========================================================
    # SAVE MODEL
    # ========================================================

    print("\nSaving trained model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    model_size_mb = sum(
        file.stat().st_size
        for file in MODEL_DIR.rglob("*")
        if file.is_file()
    ) / (1024 * 1024)

    # ========================================================
    # FINAL EVALUATION
    # ========================================================

    results = []

    for split in ["INTERNAL_TEST", "EXTERNAL_TEST"]:

        metrics = evaluate_model(
            model,
            tokenized[split],
            split,
            threshold
        )

        results.append(metrics)

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    report = {
        "model": MODEL_NAME,
        "training_method": "Partial fine-tuning",
        "frozen_transformer_layers": 4,
        "trainable_transformer_layers": 2,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "training_records": len(datasets["TRAIN"]),
        "validation_records": len(datasets["VALIDATION"]),
        "training_time_seconds": training_time,
        "selected_threshold": threshold,
        "model_size_mb": model_size_mb,
        "device": str(DEVICE),
        "results": results
    }

    json_path = REPORT_DIR / "distilbert_metrics.json"
    csv_path = REPORT_DIR / "distilbert_metrics.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    pd.DataFrame(results).to_csv(
        csv_path,
        index=False,
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("DISTILBERT TRAINING SUMMARY")
    print("=" * 65)

    print(f"Training records: {len(datasets['TRAIN']):,}")
    print(f"Training time: {training_time / 60:.2f} minutes")
    print(f"Selected threshold: {threshold:.4f}")
    print(f"Model size: {model_size_mb:.2f} MB")

    print(f"\nModel saved to:\n{MODEL_DIR}")
    print(f"Metrics saved to:\n{json_path}")
    print(f"Metrics CSV saved to:\n{csv_path}")

    print("\nDistilBERT training completed successfully.")


if __name__ == "__main__":
    main()
