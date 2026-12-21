# PhishGuard-AI Model Comparison

Metrics are reported separately for each evaluation split.

| model                        | dataset         |   samples |   accuracy |   precision |   recall |     f1 |   pr_auc |    fpr |    fnr |
|:-----------------------------|:----------------|----------:|-----------:|------------:|---------:|-------:|---------:|-------:|-------:|
| PCR-DistilBERT               | INTERNAL_TEST   |      1752 |     0.9817 |      0.9726 |   0.9786 | 0.9756 |   0.9965 | 0.0164 | 0.0214 |
| Standard DistilBERT          | INTERNAL_TEST   |      1752 |     0.9812 |      0.9755 |   0.974  | 0.9748 |   0.9963 | 0.0146 | 0.026  |
| TF-IDF + Logistic Regression | INTERNAL_TEST   |      1752 |     0.9852 |      0.9831 |   0.9771 | 0.9801 |   0.9979 | 0.01   | 0.0229 |
| PCR-DistilBERT               | EXTERNAL_TEST   |     11502 |     0.5532 |      0.6314 |   0.3434 | 0.4449 |   0.5973 | 0.2183 | 0.6566 |
| Standard DistilBERT          | EXTERNAL_TEST   |     11502 |     0.5229 |      0.5761 |   0.3207 | 0.412  |   0.5499 | 0.257  | 0.6793 |
| TF-IDF + Logistic Regression | EXTERNAL_TEST   |     11502 |     0.7217 |      0.7466 |   0.7056 | 0.7255 |   0.8338 | 0.2608 | 0.2944 |
| PCR-DistilBERT               | PARAPHRASE_TEST |        45 |     1      |      1      |   1      | 1      |   1      | 0      | 0      |
| Standard DistilBERT          | PARAPHRASE_TEST |        45 |     1      |      1      |   1      | 1      |   1      | 0      | 0      |
| PCR-DistilBERT               | VALIDATION      |      1751 |     0.9714 |      0.9548 |   0.9694 | 0.962  |   0.995  | 0.0273 | 0.0306 |

## Experimental notes

- Internal and external test results are separate.
- Validation results must not be presented as test results.
- The paraphrase test contains 45 held-out automatically generated candidates.
- These candidates were not fully human-reviewed.
- Both PCR and Standard DistilBERT achieved the same paraphrase-test F1 in the reported run.
- No claim of PCR superiority on paraphrases is supported by equal F1 scores.
