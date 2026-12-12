from sklearn.datasets import load_iris
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression

# Task 1.1: Load Iris dataset
iris_data = load_iris()
df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
df["target"] = iris_data.target

print("===== TASK 1.1: DATASET PREVIEW =====")
print(df.head())
print("\n===== CLASS COUNTS =====")
print(df["target"].value_counts().sort_index())

# Task 1.2: Train-test split
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n===== TASK 1.2: TRAIN-TEST SPLIT =====")
print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")
print(f"Training class counts:\n{y_train.value_counts().sort_index()}")
print(f"Testing class counts:\n{y_test.value_counts().sort_index()}")

# Task 2: Stratified 5-fold cross-validation
model = LogisticRegression(max_iter=200, solver="liblinear")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=skf)

print("\n===== TASK 2: STRATIFIED 5-FOLD CROSS-VALIDATION =====")
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV score: {cv_scores.mean():.3f}")
print(f"Std of CV scores across folds: {cv_scores.std():.3f}")

# Task 3.1: Train-test evaluation
model.fit(X_train, y_train)
test_score = model.score(X_test, y_test)

print("\n===== TASK 3.1: TRAIN-TEST EVALUATION =====")
print(f"Test score (train-test split): {test_score:.3f}")

# Repeat split with different random seeds
seed_scores = []

for seed in (1, 2, 3):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    seed_model = LogisticRegression(max_iter=200, solver="liblinear")
    seed_model.fit(Xtr, ytr)
    score = seed_model.score(Xte, yte)
    seed_scores.append(score)
    print(f"random_state={seed}: test score = {score:.3f}")

split_std = np.std(seed_scores)

print(f"Std of split scores across seeds: {split_std:.3f}")

# Task 3.2: Comparison
print("\n===== TASK 3.2: COMPARISON =====")
print(f"Mean cross-validation score: {cv_scores.mean():.3f}")
print(f"Single split score (random_state=42): {test_score:.3f}")
print(f"Std of three split scores: {split_std:.3f}")
print(f"Std of five CV fold scores: {cv_scores.std():.3f}")
print("Cross-validation averages performance over five stratified folds.")
print("Train-test split provides one estimate and can vary with the random seed.")
