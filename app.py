
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch

from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification 

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

TFIDF_PATH = ROOT / "models" / "tfidf_logistic_regression.joblib"
STANDARD_PATH = ROOT / "models" / "distilbert_standard"
PCR_PATH = ROOT / "models" / "distilbert_pcr"

COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"

DEVICE = torch.device("cpu")

MODEL_OPTIONS = [
    "TF-IDF + Logistic Regression",
    "Standard DistilBERT",
    "PCR-DistilBERT",
]

st.set_page_config(
    page_title="PhishGuard-AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_tfidf():
    if not TFIDF_PATH.exists():
        raise FileNotFoundError(f"Model not found: {TFIDF_PATH}")

    saved = joblib.load(TFIDF_PATH)

    return {
        "model": saved["model"],
        "threshold": float(saved["threshold"]),
        "positive_label": saved["positive_label"],
        "name": saved.get("model_name", "TF-IDF"),
    }


@st.cache_resource
def load_transformer(model_path_string):
    model_path = Path(model_path_string)

    if not model_path.exists():
        raise FileNotFoundError(f"Model folder not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def get_model_path(model_name):
    if model_name == "Standard DistilBERT":
        return STANDARD_PATH

    if model_name == "PCR-DistilBERT":
        return PCR_PATH

    raise ValueError("Unknown transformer model.")


def get_threshold(model_name):
    if model_name == "TF-IDF + Logistic Regression":
        return load_tfidf()["threshold"]

    if model_name == "Standard DistilBERT":
        return 0.48

    if model_name == "PCR-DistilBERT":
        return 0.72

    raise ValueError("Unknown model.")


# ============================================================
# PREDICTION
# ============================================================

def predict_tfidf(email_text):
    saved = load_tfidf()

    model = saved["model"]
    threshold = saved["threshold"]
    positive_label = saved["positive_label"]

    probabilities = model.predict_proba([email_text])[0]
    classes = list(model.classes_)

    positive_index = None

    for index, label in enumerate(classes):
        if str(label).strip().lower() == str(positive_label).strip().lower():
            positive_index = index
            break

    if positive_index is None:
        # Fallback for binary classification.
        positive_index = 1

    phishing_probability = float(probabilities[positive_index])

    return phishing_probability, threshold


def predict_transformer(email_text, model_name):
    model_path = get_model_path(model_name)

    tokenizer, model = load_transformer(str(model_path))

    encoded = tokenizer(
        email_text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    with torch.no_grad():
        outputs = model(**encoded)
        probabilities = torch.softmax(outputs.logits, dim=1)

    # Class 1 represents PHISHING in the project dataset.
    phishing_probability = float(probabilities[0][1].item())

    return phishing_probability, get_threshold(model_name)


def predict_email(email_text, model_name):
    if model_name == "TF-IDF + Logistic Regression":
        return predict_tfidf(email_text)

    return predict_transformer(email_text, model_name)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛡️ PhishGuard-AI")

st.sidebar.caption("AI-powered phishing email detection")

page = st.sidebar.radio(
    "Navigation",
    ["Email Detection", "Model Comparison", "About"],
)

st.sidebar.divider()

st.sidebar.info(
    "Research prototype for phishing email detection "
    "and paraphrase robustness evaluation."
)


# ============================================================
# EMAIL DETECTION PAGE
# ============================================================

if page == "Email Detection":

    st.title("🛡️ PhishGuard-AI")
    st.subheader("Intelligent Phishing Email Detection")

    st.write(
        "Select a trained model, enter an email message, "
        "and analyze whether it may be phishing."
    )

    selected_model = st.selectbox(
        "Select Detection Model",
        MODEL_OPTIONS,
    )

    email_text = st.text_area(
        "Email Content",
        height=220,
        placeholder=(
            "Paste the email subject and body here...\n\n"
            "Example: Your account has been suspended. "
            "Click here to verify your information."
        ),
    )

    analyze = st.button(
        "Analyze Email",
        type="primary",
        use_container_width=True,
    )

    if analyze:

        if not email_text.strip():
            st.warning("Please enter email content first.")

        elif len(email_text.strip()) < 10:
            st.warning("Please enter a longer email message.")

        else:
            with st.spinner(
                f"Analyzing email using {selected_model}..."
            ):
                try:
                    phishing_probability, threshold = predict_email(
                        email_text.strip(),
                        selected_model,
                    )

                    legitimate_probability = 1.0 - phishing_probability

                    is_phishing = phishing_probability >= threshold

                    st.divider()
                    st.subheader("Analysis Result")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        if is_phishing:
                            st.error("⚠️ PHISHING DETECTED")
                        else:
                            st.success("✅ LEGITIMATE")

                    with col2:
                        st.metric(
                            "Phishing Probability",
                            f"{phishing_probability * 100:.2f}%",
                        )

                    with col3:
                        st.metric(
                            "Legitimate Probability",
                            f"{legitimate_probability * 100:.2f}%",
                        )

                    st.write("**Prediction Confidence Distribution**")

                    probability_data = pd.DataFrame(
                        {
                            "Class": ["Legitimate", "Phishing"],
                            "Probability": [
                                legitimate_probability,
                                phishing_probability,
                            ],
                        }
                    )

                    st.bar_chart(
                        probability_data.set_index("Class")
                    )

                    st.write(
                        f"**Decision threshold:** {threshold:.3f}"
                    )

                    st.write(
                        f"**Selected model:** {selected_model}"
                    )

                    if is_phishing:
                        st.warning(
                            "This message was classified as phishing. "
                            "Avoid clicking suspicious links or sharing "
                            "sensitive information."
                        )
                    else:
                        st.info(
                            "The model classified this message as legitimate. "
                            "This does not guarantee that the email is safe."
                        )

                    with st.expander("View submitted email"):
                        st.text(email_text)

                except Exception as error:
                    st.error(
                        "Prediction failed. Check that the selected "
                        "model files and dependencies are available."
                    )
                    st.exception(error)


# ============================================================
# MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Evaluation results generated by the model comparison script."
    )

    if not COMPARISON_PATH.exists():
        st.warning(
            "Comparison report not found. Run File 15 first."
        )

    else:
        results = pd.read_csv(COMPARISON_PATH)

        st.subheader("Evaluation Results")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
        )

        available_datasets = results["dataset"].dropna().unique().tolist()

        selected_dataset = st.selectbox(
            "Select Evaluation Dataset",
            available_datasets,
        )

        filtered = results[
            results["dataset"] == selected_dataset
        ].copy()

        if not filtered.empty:
            st.subheader(f"F1 Score — {selected_dataset}")

            chart_data = filtered[
                ["model", "f1"]
            ].set_index("model")

            st.bar_chart(chart_data)

            if "pr_auc" in filtered.columns:
                st.subheader(f"PR-AUC — {selected_dataset}")

                pr_data = filtered[
                    ["model", "pr_auc"]
                ].set_index("model")

                st.bar_chart(pr_data)

        st.caption(
            "Results are taken directly from reports/model_comparison.csv."
        )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":

    st.title("About PhishGuard-AI")

    st.markdown(
        """
        ### Project Overview

        PhishGuard-AI is a research prototype that investigates
        phishing email detection and robustness against
        meaning-preserving paraphrases.

        ### Evaluated Models

        1. TF-IDF + Logistic Regression
        2. Standard DistilBERT
        3. PCR-DistilBERT

        ### Research Question

        Does paraphrase consistency training improve phishing
        email detection robustness against meaning-preserving
        paraphrases?

        ### Evaluation Metrics

        - Accuracy
        - Precision
        - Recall
        - F1-score
        - PR-AUC
        - False Positive Rate
        - False Negative Rate

        ### Research Limitations

        - The paraphrase evaluation contains only 45 held-out samples.
        - The generated paraphrases have not all undergone human review.
        - The application is a research prototype, not a production
          email security system.
        - A legitimate prediction does not guarantee email safety.
        """
    )

    st.divider()

    st.write("**PhishGuard-AI | Research Project**")
    st.write("Machine Learning and Natural Language Processing")
