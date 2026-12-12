import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("===== LAB 18: INTRO TO CLUSTERING (K-MEANS) =====")

# Task 1: Generate sample dataset
X, _ = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=0
)

plt.figure()
plt.scatter(X[:, 0], X[:, 1], s=50)
plt.title("Sample Dataset Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.savefig("dataset.png")
plt.close()

print("Dataset shape:", X.shape)

# Task 2.1: Elbow method and silhouette scores
inertia = []
sil = {}

print("\n===== ELBOW AND SILHOUETTE RESULTS =====")

for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    km.fit(X)
    inertia.append(km.inertia_)

    if k >= 2:
        sil[k] = silhouette_score(X, km.labels_)
        print(f"k={k} inertia={km.inertia_:.1f} silhouette={sil[k]:.3f}")
    else:
        print(f"k={k} inertia={km.inertia_:.1f}")

plt.figure()
plt.plot(range(1, 9), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.savefig("elbow.png")
plt.close()

best_k = max(sil, key=sil.get)
print("Best k by silhouette:", best_k)

# Task 2.2: Final K-Means model
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=0)
y_kmeans = kmeans.fit_predict(X)

# Task 3: Visualize clusters and centroids
plt.figure()
plt.scatter(X[:, 0], X[:, 1], s=50, c=y_kmeans, cmap="viridis")
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    c="red",
    marker="X",
    label="Centroids"
)
plt.title("K-Means Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.savefig("clusters.png")
plt.close()

sizes = np.bincount(y_kmeans)
print("\nCluster sizes:", sizes.tolist(), "total:", sizes.sum())
print("Centroids:")
print(np.round(kmeans.cluster_centers_, 2))

print("\nGenerated plots: dataset.png, elbow.png, clusters.png")
print("===== LAB 18 COMPLETED =====")
