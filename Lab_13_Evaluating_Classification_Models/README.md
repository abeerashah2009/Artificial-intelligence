# Lab 13: Evaluating Classification Models

## Objectives

- Generate and interpret a confusion matrix.
- Evaluate classification performance.
- Calculate precision, recall, and F1-score.
- Understand classification evaluation metrics.

## Environment

- Ubuntu 24.04.5
- Python 3.12.3
- Scikit-learn 1.5.2
- NumPy 2.1.2
- Matplotlib 3.9.2

## Dataset and Model

- Dataset: Iris
- Model: Random Forest Classifier
- Training/testing split: 70% / 30%
- Random state: 42
- Training samples: 105
- Testing samples: 45

## Task 1: Confusion Matrix

```text
[[19  0  0]
 [ 0 13  0]
 [ 0  0 13]]
```

All 45 test samples were classified correctly.

### Confusion Matrix Visualization

![Confusion Matrix](cm.png)

## Task 2: Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Setosa | 1.00 | 1.00 | 1.00 | 19 |
| Versicolor | 1.00 | 1.00 | 1.00 | 13 |
| Virginica | 1.00 | 1.00 | 1.00 | 13 |

- Accuracy: 1.00 (100%)
- Macro average: 1.00
- Weighted average: 1.00

## Task 3: Interpretation

The confusion matrix shows that all samples were correctly classified.

- Precision measures the correctness of positive predictions.
- Recall measures how many actual samples were correctly identified.
- F1-score combines precision and recall.

All three classes achieved precision, recall, and F1-scores of 1.00. No classification errors occurred in this test split.

## Project Files

- `evaluate.py` — Model training and evaluation.
- `cm.png` — Confusion matrix visualization.
- `report.txt` — Detailed interpretation.
- `requirements.txt` — Required packages.
- `evidence/` — Task outputs and environment evidence.

## How to Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python evaluate.py
```

## Conclusion

The Random Forest classifier achieved 100% accuracy on this Iris test split. The confusion matrix and classification report confirm that all 45 test samples were correctly classified.
