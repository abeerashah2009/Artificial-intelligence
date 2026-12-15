import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("=== TASK 1: LOAD IRIS DATASET ===")
iris = load_iris()
X = iris.data
y = iris.target
print("Shape:", X.shape)
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

print("\n=== TASK 2: STANDARDIZE FEATURES ===")
scaler = StandardScaler()
X_std = scaler.fit_transform(X)
print("Mean after scaling:", np.round(X_std.mean(axis=0), 3))
print("Std after scaling:", np.round(X_std.std(axis=0), 3))

print("\n=== TASK 3: APPLY PCA ===")
pca = PCA()
X_pca = pca.fit_transform(X_std)
print("Transformed shape:", X_pca.shape)

print("\n=== TASK 4: EXPLAINED VARIANCE ===")
ratio = pca.explained_variance_ratio_
cumulative = np.cumsum(ratio)
print("Explained variance ratio:", np.round(ratio, 4))
print("Cumulative variance:", np.round(cumulative, 4))

plt.figure(figsize=(10, 7))
plt.plot(range(1, X.shape[1] + 1), ratio, marker="o", linestyle="--")
plt.title("Explained Variance by Principal Components")
plt.xlabel("Number of Components")
plt.ylabel("Explained Variance Ratio")
plt.xticks(range(1, X.shape[1] + 1))
plt.grid(True)
plt.tight_layout()
plt.savefig("scree.png", dpi=100)
plt.close()
print("Saved scree.png")

pca95 = PCA(n_components=0.95)
X_pca95 = pca95.fit_transform(X_std)
print("Components for 95% variance:", pca95.n_components_)

print("\n=== TASK 5: CLASSIFICATION ===")
def evaluate(features):
    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=0.3, random_state=42
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return accuracy_score(y_test, model.predict(X_test))

X_pca_2 = X_pca[:, :2]
accuracy_pca = evaluate(X_pca_2)
accuracy_all = evaluate(X_std)

print(f"Accuracy with 2 PCA components: {accuracy_pca:.4f}")
print(f"Accuracy with all 4 features: {accuracy_all:.4f}")

results = pd.DataFrame({
    "Method": ["2 PCA components", "All 4 standardized features"],
    "Accuracy": [accuracy_pca, accuracy_all]
})
results.to_csv("classification_results.csv", index=False)
print("\nClassification results:")
print(results.to_string(index=False))

print("\n=== LAB 37 COMPLETE ===")
