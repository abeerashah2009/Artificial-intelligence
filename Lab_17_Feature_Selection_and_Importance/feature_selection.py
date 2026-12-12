import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("===== LAB 17: FEATURE SELECTION AND IMPORTANCE =====")

# Load dataset
dataset = load_breast_cancer(as_frame=True)
X = dataset.data
y = dataset.target

print(f"Dataset rows: {X.shape[0]}")
print(f"Original features: {X.shape[1]}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train initial Random Forest
forest = RandomForestClassifier(random_state=42)
forest.fit(X_train, y_train)

# Feature importance ranking
importance = pd.Series(
    forest.feature_importances_, index=X.columns
).sort_values(ascending=False)

print("\n===== TOP 5 IMPORTANT FEATURES =====")
print(importance.head(5).to_string())

# Save feature importance chart
plt.figure(figsize=(12, 9))
importance.sort_values().plot(kind="barh")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("importances.png", dpi=150)
plt.close()

# Baseline accuracy
baseline_predictions = forest.predict(X_test)
baseline_accuracy = accuracy_score(y_test, baseline_predictions)

print(f"\nOriginal feature accuracy: {baseline_accuracy:.4f}")

# Test three feature importance thresholds
print("\n===== FEATURE SELECTION EXPERIMENTS =====")

for threshold in [0.01, 0.02, 0.03]:
    selected_features = importance[importance >= threshold].index.tolist()
    removed_features = importance[importance < threshold].index.tolist()

    reduced_model = RandomForestClassifier(random_state=42)
    reduced_model.fit(X_train[selected_features], y_train)

    predictions = reduced_model.predict(X_test[selected_features])
    reduced_accuracy = accuracy_score(y_test, predictions)

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Features retained: {len(selected_features)}")
    print(f"Features removed: {len(removed_features)}")
    print(f"Removed feature names: {removed_features}")
    print(f"Reduced accuracy: {reduced_accuracy:.4f}")
    print(f"Accuracy change: {reduced_accuracy - baseline_accuracy:+.4f}")

print("\nChart saved: importances.png")
print("===== LAB 17 EXECUTION COMPLETED =====")
