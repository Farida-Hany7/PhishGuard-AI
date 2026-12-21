from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(ROOT / "data/processed/phishing_training_dataset.csv")
saved = joblib.load(ROOT / "models/tfidf_logistic_regression.joblib")

df["text"] = df["text"].fillna("").astype(str)
df["label"] = df["label"].astype(str).str.upper().str.strip()
df["split"] = df["split"].astype(str).str.upper().str.strip()

test = df[df["split"] == "EXTERNAL_TEST"].copy()

test["probability"] = saved["model"].predict_proba(
    test["text"].tolist()
)[:, 1]

test["prediction"] = (
    test["probability"] >= saved["threshold"]
).astype(int)

fp = test[
    (test["label"] == "LEGITIMATE") &
    (test["prediction"] == 1)
].copy()

fp["length"] = fp["text"].str.len()
fp = fp.sort_values("probability", ascending=False)

output = ROOT / "reports/external_false_positives_sample.csv"
fp[["text", "probability", "length"]].head(30).to_csv(
    output, index=False
)

print("Total False Positives:", len(fp))
print("Saved:", output)
print("\nTop 10 False Positive probabilities:")
print(fp[["probability", "length"]].head(10).to_string(index=False))
