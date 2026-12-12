import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Reproducible synthetic dataset
np.random.seed(42)

n = 300
feature1 = np.random.uniform(0, 100, n)
feature2 = np.random.normal(50000, 20000, n)

score = (
    0.6 * ((feature1 - feature1.mean()) / feature1.std())
    + 0.4 * ((feature2 - feature2.mean()) / feature2.std())
    + np.random.normal(0, 0.5, n)
)

target = (score > 0).astype(int)

df = pd.DataFrame({
    "feature1": feature1,
    "feature2": feature2,
    "target": target
})

print("Dataset shape:", df.shape)
print("\nFeature summary:")
print(df.describe())

# Split before scaling
X = df[["feature1", "feature2"]]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize using training data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nScaled training means:")
print(X_train_scaled.mean(axis=0))

print("\nScaled training standard deviations:")
print(X_train_scaled.std(axis=0))

# Logistic regression without scaling
raw_model = LogisticRegression(max_iter=1000, solver="liblinear")
raw_model.fit(X_train, y_train)
raw_predictions = raw_model.predict(X_test)
raw_accuracy = accuracy_score(y_test, raw_predictions)

# Logistic regression with scaling
scaled_model = LogisticRegression(max_iter=1000, solver="liblinear")
scaled_model.fit(X_train_scaled, y_train)
scaled_predictions = scaled_model.predict(X_test_scaled)
scaled_accuracy = accuracy_score(y_test, scaled_predictions)

print("\n===== MODEL COMPARISON =====")
print(f"Accuracy without scaling: {raw_accuracy:.4f}")
print(f"Accuracy with scaling:    {scaled_accuracy:.4f}")

print("\nFeature scaling experiment completed successfully.")
