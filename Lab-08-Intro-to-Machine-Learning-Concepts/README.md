# Lab 08 - Intro to Machine Learning Concepts

## Objectives
- Understand fundamental machine learning concepts.
- Differentiate supervised and unsupervised learning.
- Identify practical tasks for each learning type.
- Understand when to use each approach.

## Environment
- OS: Ubuntu 24.04
- Python: 3.12.3
- Scikit-learn: 1.5.2
- Matplotlib: 3.11.2
- Virtual environment: `~/mlenv`

## Task 1 - Supervised vs Unsupervised Learning
- Explained supervised learning and labeled data.
- Explained unsupervised learning and unlabeled data.
- Compared prediction with pattern discovery.
- Documented classification, regression, and cluster analysis.

Evidence: `Task-01-Supervised-vs-Unsupervised/evidence/`

## Task 2 - Example Tasks
Supervised examples:
- Classification: Email spam detection.
- Regression: House price prediction.

Unsupervised examples:
- Clustering: Customer segmentation.
- Dimensionality reduction: PCA.

Practical implementations:
- k-NN classification using the Iris dataset.
- k-Means clustering using generated sample data.
- Saved the clustering visualization as `kmeans_clustering.png`.

Evidence: `Task-02-Example-Tasks/evidence/`

## Task 3 - When to Use Each Approach
- Supervised learning: Use when labeled data is available and predictions are required.
- Unsupervised learning: Use when discovering hidden patterns in unlabeled data.
- Documented practical use cases for both approaches.

Evidence: `Task-03-When-to-Use-Each-Approach/evidence/`

## Project Files
- `ml_concepts.py` - Machine learning examples.
- `execution_output.txt` - Complete execution output.
- `Task-01-Supervised-vs-Unsupervised/` - Theory and evidence.
- `Task-02-Example-Tasks/` - Examples, evidence, and clustering graph.
- `Task-03-When-to-Use-Each-Approach/` - Practical usage notes and evidence.

## Run Instructions

```bash
source ~/mlenv/bin/activate
cd ~/Artificial-intelligence/Lab-08-Intro-to-Machine-Learning-Concepts
python ml_concepts.py
```

## Conclusion
Explored supervised and unsupervised machine learning concepts through theoretical explanations and practical Python implementations. Successfully performed k-NN classification and k-Means clustering using Scikit-learn.
