@'
# PhishGuard-AI

## Project Overview
PhishGuard-AI is a research-based phishing email detection system.
It compares three machine learning and deep learning approaches:

1. TF-IDF + Logistic Regression
2. Standard DistilBERT
3. PCR-DistilBERT (Paraphrase Consistency Regularization)

The project investigates whether paraphrase consistency training improves phishing email detection robustness.

## Main Features
- Email text classification.
- Phishing and legitimate probability scores.
- Comparison of three trained models.
- Internal and external test evaluation.
- Paraphrase test evaluation.
- False-positive error analysis.
- Streamlit web interface.

## Project Structure
- app.py: Streamlit application.
- models/: Trained model files.
- data/processed/: Processed datasets and paraphrase pairs.
- reports/: Evaluation results and analysis.
- src/: Data preparation, training, and evaluation scripts.

## Requirements
Python 3.12 is used for this project.
Install dependencies using:

```bash
pip install -r requirements.txt