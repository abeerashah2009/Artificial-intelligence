
# Lab 15: Overfitting vs. Underfitting

## Objectives

- Understand overfitting and underfitting in machine learning.
- Load and split the Iris dataset into training and validation sets.
- Train a Decision Tree classifier.
- Evaluate model performance using different maximum tree depths.
- Compare training and validation accuracy.
- Visualize the effect of model complexity.

## Environment

- OS: Ubuntu 24.04
- Python: 3.12
- Scikit-learn: 1.5.2
- NumPy: 2.5.5
- Matplotlib: 3.11.2

## Task 1: Dataset Loading and Basic Model

Loaded the Iris dataset using Scikit-learn.

- Total samples: 150
- Features: 4
- Classes: 3
- Training samples: 105
- Validation samples: 45
- Train-test split: 70/30
- Random state: 42

An unrestricted Decision Tree classifier was trained.

| Metric | Accuracy |
|---|---:|
| Training Score | 1.000 |
| Validation Score | 1.000 |

## Task 2: Model Complexity

Trained Decision Tree models with maximum depths from 1 to 9.

| Maximum Depth | Training Score | Validation Score |
|---:|---:|---:|
| 1 | 0.648 | 0.711 |
| 2 | 0.943 | 0.978 |
| 3 | 0.952 | 1.000 |
| 4 | 0.971 | 1.000 |
| 5 | 0.990 | 1.000 |
| 6 | 1.000 | 1.000 |
| 7 | 1.000 | 1.000 |
| 8 | 1.000 | 1.000 |
| 9 | 1.000 | 1.000 |

- First depth achieving 100% training accuracy: 6
- Best validation accuracy: 1.000
- Best validation depth: 3

## Task 3: Underfitting and Overfitting Analysis

### Underfitting

At depth 1:

- Training accuracy: 64.8%
- Validation accuracy: 71.1%

The shallow tree has limited complexity and does not learn the dataset patterns sufficiently. This indicates possible underfitting.

### Overfitting

Overfitting occurs when a model performs very well on training data but performs worse on unseen validation data.

In this experiment, the deeper trees achieved 100% training accuracy without a reduction in validation accuracy. Therefore, significant overfitting was not observed on this particular Iris dataset split.

### Generalization

Depth 3 achieved 95.2% training accuracy and 100% validation accuracy. It provides strong validation performance with less complexity than deeper trees.

## Visualization

The following plot compares training and validation accuracy across different tree depths.

![Decision Tree Performance](depth.png)

## Evidence

- `evidence/task_results.txt` - Execution output and model evaluation results.
- `depth.png` - Training and validation accuracy plot.

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the experiment:

```bash
export MPLBACKEND=Agg
python overfit.py
```

## Conclusion

This lab demonstrated how Decision Tree complexity affects training and validation performance.

A shallow tree can underfit the data, while a highly complex tree can potentially overfit. The experiment showed that depth 3 achieved the best validation accuracy of 100%.

The results demonstrate the importance of selecting an appropriate model complexity to achieve good generalization.
