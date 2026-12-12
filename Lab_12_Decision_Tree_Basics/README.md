# Lab 12: Decision Tree Basics

## Objectives
- Understand Decision Tree classification.
- Train a Decision Tree using the Iris dataset.
- Visualize the decision tree.
- Analyze feature importance.

## Environment
- Ubuntu 24.04.5
- Python 3.12.3
- NumPy 2.0.1
- Pandas 2.2.2
- Scikit-learn 1.5.1
- Matplotlib 3.9.2
- Graphviz 2.43.0

## Task 1: Model Training and Evaluation
Dataset: Iris

- Training samples: 105
- Testing samples: 45
- Training accuracy: 1.00
- Testing accuracy: 1.00

## Task 2: Decision Tree Visualization
- Generated text-based decision tree.
- Generated Graphviz visualization.
- Saved graphical output as iris_tree.png.

![Decision Tree](iris_tree.png)

## Task 3: Feature Importance

| Feature | Importance |
|---|---:|
| Sepal length | 0.00 |
| Sepal width | 0.02 |
| Petal length | 0.42 |
| Petal width | 0.56 |
| Total | 1.00 |

Petal width and petal length are the most influential features.

## Evidence
The evidence directory contains environment, model training, tree visualization, and feature importance results.

## How to Run
1. Create a Python virtual environment.
2. Install packages from requirements.txt.
3. Run python dt.py.

## Conclusion
The Decision Tree achieved 100% training and testing accuracy on the selected Iris dataset split. Petal measurements contributed most to the model's decisions.
