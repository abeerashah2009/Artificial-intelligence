# Lab 11: K-Nearest Neighbors Classification

## Objective
Understand and implement the K-Nearest Neighbors (KNN) classification algorithm using Python and Scikit-learn.

## Environment
- OS: Ubuntu 24.04
- Python: 3.12
- NumPy: 2.1.3
- Scikit-learn: 1.5.2
- Matplotlib: 3.9.2
- Dataset: Iris

## Task 1: Load and Split Dataset
- Loaded the Iris dataset using `load_iris()`.
- Separated features (X) and target labels (y).
- Split the dataset into 80% training and 20% testing data.
- Training samples: 120
- Testing samples: 30

## Task 2: Train KNN Classifier
- Imported `KNeighborsClassifier`.
- Initialized the model with `n_neighbors=3`.
- Trained the model using `fit()`.
- Evaluated test accuracy using `score()`.

**Test accuracy with k=3: 1.0000 (100%)**

## Task 3: Compare Different k Values
- Evaluated values of k from 1 to 15.
- Calculated accuracy using `accuracy_score()`.
- Generated a comparison plot using Matplotlib.
- Saved the plot as `knn_accuracy.png`.

**Best k: 1**

**Best accuracy: 1.0000 (100%)**

## Key Learning
- KNN classifies samples using their nearest neighbors.
- The value of k influences classification performance.
- Accuracy helps evaluate model predictions.
- Different k values can produce different results.

## Files
- `knn.py` - Complete KNN implementation.
- `knn_accuracy.png` - Accuracy comparison plot.
- `evidence/knn-results.txt` - Execution results.

## Conclusion
Successfully implemented and evaluated a KNN classification model using the Iris dataset. Tested 15 different neighbor values and achieved 100% test accuracy with the best-performing value of k.
