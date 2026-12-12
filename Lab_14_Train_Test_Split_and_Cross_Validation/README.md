
# Lab 14: Train-Test Split and Cross-Validation

## Objectives

- Load and explore the Iris dataset.
- Understand training and testing datasets.
- Apply stratified train-test splitting.
- Implement stratified 5-fold cross-validation.
- Evaluate a Logistic Regression model.
- Compare evaluation results using different random seeds.

## Environment

- Operating System: Ubuntu 24.04
- Python: 3.12
- Scikit-learn: 1.5.2
- Pandas: 2.2.3
- NumPy: 2.1.2

## Task 1: Load and Explore Dataset

Dataset: Iris (Scikit-learn built-in dataset)

- Total records: 150
- Features: 4
- Classes: 3
- Records per class: 50

## Task 2: Train-Test Split

Configuration:

- Test size: 20%
- Random state: 42
- Stratification: Enabled

Results:

| Dataset | Shape |
|---|---|
| Training | (120, 4) |
| Testing | (30, 4) |

Class distribution:

- Training: 40 records per class.
- Testing: 10 records per class.

## Task 3: Stratified 5-Fold Cross-Validation

Model: Logistic Regression

Configuration:

- Maximum iterations: 200
- Solver: liblinear
- Number of folds: 5
- Shuffle: True
- Random state: 42

Cross-validation scores:

`[0.9667, 1.0000, 0.9000, 0.9333, 1.0000]`

- Mean CV score: **0.960**
- Standard deviation: **0.039**

## Task 4: Model Evaluation

Single train-test split score:

**0.967**

Results with different random seeds:

| Random State | Test Score |
|---|---:|
| 1 | 0.967 |
| 2 | 1.000 |
| 3 | 0.933 |

Standard deviation across split scores: **0.027**

## Comparison

The single train-test split achieved a score of 0.967, while the mean five-fold cross-validation score was 0.960.

The results demonstrate that model performance can vary depending on the random split.

Cross-validation evaluates the model using multiple folds and provides an average performance estimate.

## How to Run

Create and activate the virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python split_lab.py
```

## Evidence

The `evidence/` directory contains the program output for:

- Dataset exploration
- Train-test splitting
- Cross-validation
- Model evaluation
- Random-seed comparison

## Conclusion

This lab successfully demonstrated dataset exploration, stratified train-test splitting, five-fold cross-validation, Logistic Regression evaluation, and comparison of model performance across different random seeds.
