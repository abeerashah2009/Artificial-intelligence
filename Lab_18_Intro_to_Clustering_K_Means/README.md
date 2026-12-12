# Lab 18: Intro to Clustering (K-Means)

## Overview

This lab demonstrates unsupervised machine learning using the K-Means clustering algorithm. A synthetic dataset is generated, different cluster counts are evaluated, and the final clusters and centroids are visualized.

## Objectives

- Understand the fundamentals of clustering.
- Generate and visualize a sample dataset.
- Apply K-Means clustering.
- Select the number of clusters using the Elbow Method and Silhouette Score.
- Visualize clusters and their centroids.

## Environment

- OS: Ubuntu 24.04
- Python: 3.12.3
- NumPy: 2.5.5
- Scikit-learn: 1.5.2
- Matplotlib: 3.9.2
- Virtual environment: `venv`

## Dataset

Generated using Scikit-learn `make_blobs` with:

- Samples: 300
- Features: 2
- Centers: 4
- Cluster standard deviation: 0.60
- Random state: 0

Dataset shape: **(300, 2)**

## Tasks Completed

### Task 1: Generate and Visualize Dataset

Generated a synthetic dataset containing 300 samples and saved its visualization as `dataset.png`.

### Task 2: Apply K-Means Clustering

Evaluated cluster counts from K=1 to K=8 using inertia. Silhouette scores were calculated for K=2 to K=8.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 1 | 2812.1 | — |
| 2 | 1190.8 | 0.543 |
| 3 | 546.9 | 0.589 |
| 4 | 212.0 | 0.682 |
| 5 | 188.8 | 0.592 |
| 6 | 170.7 | 0.493 |
| 7 | 154.9 | 0.393 |
| 8 | 137.5 | 0.321 |

**Selected cluster count: K=4**

K=4 achieved the highest silhouette score of 0.682. The inertia curve also shows a clear reduction up to four clusters.

### Task 3: Visualize Clusters and Centroids

The final K-Means model was trained with K=4.

Cluster sizes:

- Cluster 1: 75 samples
- Cluster 2: 75 samples
- Cluster 3: 75 samples
- Cluster 4: 75 samples

Total assigned samples: **300**

Centroids:

```text
[[ 0.95  4.42]
 [ 1.98  0.87]
 [-1.37  7.75]
 [-1.58  2.83]]
```

## Generated Files

- `kmeans.py` — K-Means implementation.
- `dataset.png` — Original dataset visualization.
- `elbow.png` — Elbow method plot.
- `clusters.png` — Final clusters and centroids.
- `evidence/task_results.txt` — Actual execution results.
- `requirements.txt` — Python dependencies.

## Conclusion

K-Means successfully grouped the 300 generated samples into four clusters. The silhouette score identified K=4 as the best cluster count, and the final model assigned 75 samples to each cluster.

The lab demonstrated dataset generation, cluster selection, K-Means training, centroid calculation, and visualization.

**Status:** All three lab tasks executed and output files verified.
