from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/phishing_training_dataset.csv"
MODEL_PATH = ROOT / "models/tfidf_logistic_regression.joblib"
OUTPUT_PATH = ROOT / "reports/external_length_analysis.csv"

print("=" * 65)
print("PHISHGUARD AI - EXTERNAL TEST LENGTH ANALYSIS")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

# Load original model only
saved = joblib.load(MODEL_PATH)

model = saved["model"]
threshold = float(saved["threshold"])

print(f"\nOriginal model threshold: {threshold:.7f}")

# Load external test data
df = pd.read_csv(DATA_PATH)

df["text"] = df["text"].fillna("").astype(str)
df["label"] = df["label"].astype(str).str.strip().str.upper()
df["split"] = df["split"].astype(str).str.strip().str.upper()

external = df[df["split"] == "EXTERNAL_TEST"].copy()

if external.empty:
    raise ValueError("EXTERNAL_TEST is empty.")

external["character_length"] = external["text"].str.len()

# Fixed, interpretable character-length groups
bins = [0, 400, 600, 800, 1000, float("inf")]
labels = [
    "0-400",
    "401-600",
    "601-800",
    "801-1000",
    "1000+"
]

external["length_group"] = pd.cut(
    external["character_length"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(f"\nExternal test records: {len(external):,}")
print("\nGenerating predictions using the original model...")

probabilities = model.predict_proba(
    external["text"].tolist()
)[:, 1]

external["probability"] = probabilities
external["prediction"] = (
    probabilities >= threshold
).astype(int)

external["actual"] = (
    external["label"] == "PHISHING"
).astype(int)

results = []

for group in labels:

    part = external[external["length_group"] == group].copy()

    if part.empty:
        continue

    y_true = part["actual"].to_numpy()
    y_pred = part["prediction"].to_numpy()
    y_prob = part["probability"].to_numpy()

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    result = {
        "length_group": group,
        "records": len(part),
        "legitimate_records": int((y_true == 0).sum()),
        "phishing_records": int((y_true == 1).sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": (
            average_precision_score(y_true, y_prob)
            if len(set(y_true)) == 2 else float("nan")
        ),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }

    results.append(result)

    print("\n" + "=" * 55)
    print(f"LENGTH GROUP: {group} characters")
    print("=" * 55)

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key:25}: {value:.4f}")
        else:
            print(f"{key:25}: {value}")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 65)
print("LENGTH ANALYSIS SUMMARY")
print("=" * 65)

print(result_df.to_string(index=False))
print(f"\nSaved report: {OUTPUT_PATH}")
print("\nAnalysis completed. No model was retrained or modified.")
