
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/phishing_training_dataset.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "tfidf_logistic_regression_clean_experiment.joblib"
METRICS_JSON = REPORT_DIR / "baseline_clean_experiment_metrics.json"
METRICS_CSV = REPORT_DIR / "baseline_clean_experiment_metrics.csv"

POSITIVE_LABEL = "PHISHING"


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    print("\nLoading prepared dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"text", "label", "split"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["split"] = df["split"].astype(str).str.strip().str.upper()

    # Remove empty messages
    df = df[df["text"].str.strip() != ""].copy()

    # --------------------------------------------------------
    # CLEAN EXPERIMENT: remove one confirmed contaminated row
    # --------------------------------------------------------

    contaminated_mask = (
        (df["split"] == "TRAIN") &
        (df["label"] == "LEGITIMATE") &
        df["text"].str.contains("nbformat", case=False, regex=False, na=False)
    )

    contaminated_count = int(contaminated_mask.sum())

    if contaminated_count != 1:
        raise ValueError(
            f"Expected exactly 1 contaminated training record, "
            f"but found {contaminated_count}. Aborting safely."
        )

    removed_index = df.index[contaminated_mask].tolist()
    df = df.loc[~contaminated_mask].copy()

    print("\\nCLEAN EXPERIMENT:")
    print(f"Excluded records: {contaminated_count}")
    print(f"Excluded original row index: {removed_index}")
    print("Excluded split: TRAIN")
    print("Excluded label: LEGITIMATE")

    expected_splits = [
        "TRAIN",
        "VALIDATION",
        "INTERNAL_TEST",
        "EXTERNAL_TEST"
    ]

    for split_name in expected_splits:

        part = df[df["split"] == split_name]

        if part.empty:
            raise ValueError(
                f"No records found for split: {split_name}"
            )

        if set(part["label"].unique()) != {
            "LEGITIMATE",
            "PHISHING"
        }:
            raise ValueError(
                f"{split_name} must contain both classes."
            )

    datasets = {
        name: df[df["split"] == name].copy()
        for name in expected_splits
    }

    print("\nDataset sizes:")

    for name, part in datasets.items():
        print(f"{name:15} {len(part):,}")

    return datasets


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    # F1 for every available threshold
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = f1_values.argmax()

    return float(thresholds[best_index])


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(name, dataset, model, threshold):

    X = dataset["text"].tolist()

    y_true = (
        dataset["label"] == POSITIVE_LABEL
    ).astype(int).to_numpy()

    start_time = time.perf_counter()

    probabilities = model.predict_proba(X)[:, 1]

    inference_time = time.perf_counter() - start_time

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    results = {
        "dataset": name,
        "records": int(len(dataset)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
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
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "false_negative_rate": float(
            fn / (fn + tp) if (fn + tp) else 0
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "inference_time_seconds": float(inference_time),
        "average_inference_ms_per_email": float(
            inference_time / len(dataset) * 1000
        )
    }

    print(f"\n{'=' * 60}")
    print(f"{name} RESULTS")
    print("=" * 60)

    print(f"Records:       {results['records']:,}")
    print(f"Threshold:     {threshold:.4f}")
    print(f"Accuracy:      {results['accuracy']:.4f}")
    print(f"Precision:     {results['precision']:.4f}")
    print(f"Recall:        {results['recall']:.4f}")
    print(f"F1 Score:      {results['f1']:.4f}")
    print(f"PR-AUC:        {results['pr_auc']:.4f}")
    print(f"FPR:           {results['false_positive_rate']:.4f}")
    print(f"FNR:           {results['false_negative_rate']:.4f}")

    print("\nConfusion Matrix:")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    print(
        "\nAverage inference time: "
        f"{results['average_inference_ms_per_email']:.4f} ms/email"
    )

    return results


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 65)
    print("PHISHGUARD AI - TF-IDF + LOGISTIC REGRESSION")
    print("=" * 65)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_data()

    train_df = datasets["TRAIN"]
    validation_df = datasets["VALIDATION"]

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    print("\nBuilding TF-IDF + Logistic Regression model...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                max_features=150000,
                sublinear_tf=True,
                dtype="float32"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nTraining started...")

    X_train = train_df["text"].tolist()

    y_train = (
        train_df["label"] == POSITIVE_LABEL
    ).astype(int)

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print("\nTraining completed.")
    print(f"Training time: {training_time:.2f} seconds")

    # --------------------------------------------------------
    # Select threshold using validation only
    # --------------------------------------------------------

    print("\nSelecting classification threshold using VALIDATION...")

    X_validation = validation_df["text"].tolist()

    y_validation = (
        validation_df["label"] == POSITIVE_LABEL
    ).astype(int).to_numpy()

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    best_threshold = select_threshold(
        y_validation,
        validation_probabilities
    )

    print(f"Selected threshold: {best_threshold:.4f}")

    # --------------------------------------------------------
    # Evaluate on internal and external test
    # --------------------------------------------------------

    results = []

    for split_name in ["INTERNAL_TEST", "EXTERNAL_TEST"]:

        result = evaluate_model(
            split_name,
            datasets[split_name],
            model,
            best_threshold
        )

        results.append(result)

    # --------------------------------------------------------
    # Save model and threshold
    # --------------------------------------------------------

    print("\nSaving trained model...")

    joblib.dump(
        {
            "model": model,
            "threshold": best_threshold,
            "positive_label": POSITIVE_LABEL,
            "model_name": "TF-IDF + Logistic Regression"
        },
        MODEL_PATH,
        compress=3
    )

    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    report = {
        "model_name": "TF-IDF + Logistic Regression (Clean Experiment)",
        "excluded_contaminated_records": 1,
        "experiment_note": "Excluded one confirmed contaminated TRAIN/LEGITIMATE record containing nbformat.",
        "training_records": int(len(train_df)),
        "validation_records": int(len(validation_df)),
        "training_time_seconds": float(training_time),
        "selected_threshold": float(best_threshold),
        "model_size_mb": float(model_size_mb),
        "evaluation": results
    }

    with open(METRICS_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    pd.DataFrame(results).to_csv(
        METRICS_CSV,
        index=False
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BASELINE TRAINING SUMMARY")
    print("=" * 65)

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Selected threshold: {best_threshold:.4f}")
    print(f"Model size: {model_size_mb:.2f} MB")

    print(f"\nModel saved to:\n{MODEL_PATH}")
    print(f"Metrics saved to:\n{METRICS_JSON}")
    print(f"Metrics CSV saved to:\n{METRICS_CSV}")

    print("\nBaseline training completed successfully.")


if __name__ == "__main__":
    main()
