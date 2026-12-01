import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Task 1: Load Binary Classification Dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "pass_fail":   [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print("===== DATASET =====")
print(df)

print("\n===== DATASET INFORMATION =====")
df.info()

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Visualize the original dataset
plt.figure(figsize=(8, 5))
plt.scatter(df["study_hours"], df["pass_fail"])
plt.xlabel("Study Hours")
plt.ylabel("Pass/Fail")
plt.title("Study Hours vs Pass/Fail")
plt.yticks([0, 1], ["Fail", "Pass"])
plt.grid(True)
plt.savefig("data.png")
plt.close()

# Task 2: Split Dataset
X = df[["study_hours"]]
y = df["pass_fail"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    stratify=y,
    random_state=42
)

print("\n===== DATA SPLIT =====")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train Logistic Regression Model
model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_train, y_train)

print("\n===== MODEL TRAINING =====")
print("Logistic Regression model trained successfully.")

# Task 3: Evaluate Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)

print("\n===== MODEL PREDICTIONS =====")
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
}, index=X_test["study_hours"].values)
results.index.name = "Study Hours"
print(results.sort_index())

print("\n===== MODEL ACCURACY =====")
print(f"Accuracy: {accuracy:.2%}")

print("\n===== CONFUSION MATRIX =====")
print(matrix)
print("Rows: Actual classes (0, 1)")
print("Columns: Predicted classes (0, 1)")

# Task 4: Interpret Model Coefficients
coefficient = model.coef_[0][0]
intercept = model.intercept_[0]
decision_boundary = -intercept / coefficient

print("\n===== MODEL COEFFICIENTS =====")
print(f"Coefficient: {coefficient:.4f}")
print(f"Intercept: {intercept:.4f}")

print("\n===== MODEL INTERPRETATION =====")
print("Positive coefficient:", coefficient > 0)
print("Negative intercept:", intercept < 0)
print(f"Decision boundary: {decision_boundary:.2f} study hours")

if 4 < decision_boundary < 5:
    print("Decision boundary is between 4 and 5 study hours.")
else:
    print("Decision boundary is outside the expected 4-5 hour range.")

# Plot logistic regression probability curve
hours_range = np.linspace(0, 11, 300)
probabilities = model.predict_proba(
    pd.DataFrame({"study_hours": hours_range})
)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X["study_hours"], y, label="Actual data")
plt.plot(hours_range, probabilities, label="Logistic Regression")
plt.axhline(0.5, linestyle="--", label="Probability = 0.5")
plt.axvline(decision_boundary, linestyle=":", label="Decision boundary")
plt.xlabel("Study Hours")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression: Pass/Fail Prediction")
plt.yticks([0, 0.5, 1], ["0", "0.5", "1"])
plt.legend()
plt.grid(True)
plt.savefig("pass_fail.png")
plt.close()

print("\n===== PLOTS GENERATED =====")
print("data.png")
print("pass_fail.png")
print("\nLab 10 model execution completed successfully.")
