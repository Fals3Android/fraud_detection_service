# Fraud Detection Playground

A small, self‑contained example of how to train a fraud‑detection model on
open‑source data.

* **Data source** – Kaggle “Credit Card Fraud Detection” (public, 284,807 transactions, 492 frauds).
* **Pipeline** – Standard preprocessing → Imbalance handling → Tree‑based models.
* **How to run** – `python -m src.train` (produces a metrics report).

### How to run the training script

Make sure to place your training data as `creditcard.csv` in the data folder, the training data used here was sourced from kaggle, specifically the 
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud dataset.

```bash
python -m src.train
```


### How to read the `metrics.json` file

`metrics.json` is a plain JSON object that looks like this (simplified):

```json
{
  "RandomForest": {
    "auc": 0.9986,
    "classification_report": {
      "0": {"precision": 0.999, "recall": 0.998, "f1-score": 0.9985, "support": 284315},
      "1": {"precision": 0.941, "recall": 0.985, "f1-score": 0.962, "support": 492}
    },
    "confusion_matrix": [[281233,  5822], [ 494,   498]]
  },
  "SVC": { ... }   // omitted if you removed it
}
```

| Key | Meaning |
|-----|---------|
| `auc` | Area‑under‑the‑ROC curve; a single number that tells how well the model can rank fraud vs. legit transactions. |
| `classification_report` | Per‑class precision, recall, f1‑score, and support (number of true samples). |
| `confusion_matrix` | Raw counts of **True Negatives (TN)**, **False Positives (FP)**, **False Negatives (FN)**, **True Positives (TP)** in the order `[[TN, FP], [FN, TP]]`. |

---

### Why these numbers matter for fraud confidence

| Metric | What it tells you |
|--------|-------------------|
| **AUC** | If AUC ≈ 1.0, the model can almost perfectly rank any fraudulent transaction higher than a legitimate one.  An AUC > 0.99 is excellent for fraud, because most frauds are rare and we care about the ranking more than raw accuracy. |
| **Precision** | Among all transactions the model flags as fraud, what fraction are actually fraud? A precision of 0.94 means 6 % of flagged cases are false alarms – useful when a missed fraud is costly. |
| **Recall** | Among all actual frauds, how many did the model catch? 0.98 recall means you miss only 2 % of frauds. |
| **F1‑score** | Harmonic mean of precision and recall; a single balanced view. |
| **Confusion matrix** | Directly shows the trade‑off: many FPs (false positives) can overwhelm your team, while many FNs (false negatives) let fraud slip through. You can adjust the decision threshold to shift along this matrix. |

---

