import pandas as pd
import joblib
import torch
from pathlib import Path
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "reports/external_false_positives_sample.csv"
OUTPUT = ROOT / "reports/false_positive_model_comparison.csv"

df = pd.read_csv(INPUT)
texts = df["text"].fillna("").astype(str).tolist()

# Load TF-IDF
bundle = joblib.load(ROOT / "models/tfidf_logistic_regression.joblib")
tfidf = bundle["model"]
tfidf_threshold = float(bundle["threshold"])
positive_label = bundle.get("positive_label", 1)

classes = list(tfidf.classes_)
positive_index = next(
    (i for i, c in enumerate(classes) if str(c).upper() == str(positive_label).upper()),
    1
)

tfidf_probs = tfidf.predict_proba(texts)[:, positive_index]

# Load Transformer models
def load_transformer(folder):
    path = ROOT / folder
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), local_files_only=True
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model

def predict_transformer(folder):
    tokenizer, model = load_transformer(folder)
    probabilities = []

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=128,
                return_tensors="pt"
            )
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            probabilities.append(float(probs[1]))

    return probabilities

print("Loading Standard DistilBERT...")
standard_probs = predict_transformer("models/distilbert_standard")

print("Loading PCR-DistilBERT...")
pcr_probs = predict_transformer("models/distilbert_pcr")

# Apply the official thresholds
result = df[["probability", "length"]].copy()

result["TFIDF_probability"] = tfidf_probs
result["TFIDF_prediction"] = [
    "PHISHING" if p >= tfidf_threshold else "LEGITIMATE"
    for p in tfidf_probs
]

result["Standard_probability"] = standard_probs
result["Standard_prediction"] = [
    "PHISHING" if p >= 0.48 else "LEGITIMATE"
    for p in standard_probs
]

result["PCR_probability"] = pcr_probs
result["PCR_prediction"] = [
    "PHISHING" if p >= 0.72 else "LEGITIMATE"
    for p in pcr_probs
]

result.to_csv(OUTPUT, index=False)

print("\nFALSE POSITIVE SAMPLE COMPARISON")
print("=" * 75)

for model in ["TFIDF", "Standard", "PCR"]:
    count = (result[f"{model}_prediction"] == "PHISHING").sum()
    print(f"{model:15} classified as PHISHING: {count}/30")

print("\nDETAILED RESULTS")
print("=" * 75)

for i, row in result.iterrows():
    print(f"\nEmail {i+1}")
    print(f"TF-IDF:  {row['TFIDF_prediction']:10} ({row['TFIDF_probability']:.2%})")
    print(f"Standard: {row['Standard_prediction']:10} ({row['Standard_probability']:.2%})")
    print(f"PCR:      {row['PCR_prediction']:10} ({row['PCR_probability']:.2%})")

print("\nSaved:", OUTPUT)
