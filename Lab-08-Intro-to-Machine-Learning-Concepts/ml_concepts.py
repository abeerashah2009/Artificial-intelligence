from sklearn.datasets import load_iris, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TASK 1: Supervised learning - k-NN classification
print("===== TASK 1: SUPERVISED LEARNING - k-NN =====")

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Dataset: Iris")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Algorithm: k-Nearest Neighbors")
print(f"Accuracy: {accuracy:.2f}")
print("Supervised learning uses known target labels.")

# TASK 2: Unsupervised learning - k-Means clustering
print("\n===== TASK 2: UNSUPERVISED LEARNING - K-MEANS =====")

X_blobs, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=0
)

kmeans = KMeans(
    n_clusters=4,
    random_state=0,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X_blobs)

print("Dataset samples:", len(X_blobs))
print("Algorithm: k-Means")
print("Number of clusters:", len(set(cluster_labels)))
print("Cluster distribution:", {
    int(label): int(count)
    for label, count in zip(*__import__("numpy").unique(
        cluster_labels, return_counts=True
    ))
})

plt.figure(figsize=(8, 6))
plt.scatter(
    X_blobs[:, 0],
    X_blobs[:, 1],
    c=cluster_labels,
    s=50,
    cmap="viridis"
)
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c="red",
    marker="X",
    label="Cluster Centers"
)
plt.title("k-Means Clustering - 4 Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.tight_layout()
plt.savefig("Task-02-Example-Tasks/kmeans_clustering.png", dpi=150)
plt.close()

print("Graph saved: Task-02-Example-Tasks/kmeans_clustering.png")

# TASK 3: Summary
print("\n===== TASK 3: WHEN TO USE EACH APPROACH =====")
print("Supervised: Use labeled data for prediction and classification.")
print("Unsupervised: Use unlabeled data to discover hidden patterns.")
print("k-NN is a supervised classification algorithm.")
print("k-Means is an unsupervised clustering algorithm.")
print("\nAll machine learning examples completed successfully.")
