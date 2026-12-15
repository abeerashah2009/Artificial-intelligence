import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

# Task 1: Generate imbalanced dataset
X, y = make_classification(
    n_classes=2,
    class_sep=2,
    weights=[0.99, 0.01],
    n_informative=3,
    n_redundant=1,
    flip_y=0,
    n_features=5,
    n_clusters_per_class=1,
    n_samples=1000,
    random_state=42
)

data = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
data["target"] = y

print("TASK 1: ORIGINAL CLASS DISTRIBUTION")
print(data["target"].value_counts().sort_index())

# Split before resampling to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("\nTASK 2: SMOTE BALANCING")
print("Before SMOTE:", np.bincount(y_train).tolist())

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_res).tolist())

# Task 3: Evaluate original training data
print("\nTASK 3: MODEL BEFORE SMOTE")
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# Evaluate SMOTE-balanced training data on the SAME test set
print("\nTASK 3: MODEL AFTER SMOTE")
model_res = LogisticRegression(random_state=42)
model_res.fit(X_res, y_res)
y_pred_res = model_res.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_res))
print(classification_report(y_test, y_pred_res, zero_division=0))

# Save comparison metrics
before = classification_report(
    y_test, y_pred, output_dict=True, zero_division=0
)
after = classification_report(
    y_test, y_pred_res, output_dict=True, zero_division=0
)

comparison = pd.DataFrame({
    "Metric": ["Precision", "Recall", "F1-score"],
    "Before SMOTE": [
        before["1"]["precision"],
        before["1"]["recall"],
        before["1"]["f1-score"]
    ],
    "After SMOTE": [
        after["1"]["precision"],
        after["1"]["recall"],
        after["1"]["f1-score"]
    ]
})

comparison.to_csv("smote_comparison.csv", index=False)

print("\nMINORITY CLASS COMPARISON")
print(comparison.to_string(index=False))
print("\nSaved: smote_comparison.csv")
