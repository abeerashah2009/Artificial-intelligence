# Lab 33: Hyperparameter Tuning with GridSearchCV

## Objectives
- Understand hyperparameter tuning in machine learning.
- Use GridSearchCV to find optimal SVM hyperparameters.
- Evaluate the tuned model on test data.

## Environment
- Ubuntu 24.04
- Python 3
- scikit-learn 1.5.2
- NumPy 2.5.5
- Pandas 3.1.2
- Matplotlib 3.11.2

## Task 1: Define Parameter Grid

Used Support Vector Machine (SVC) with the following parameters:

- C: `[0.1, 1, 10, 100]`
- gamma: `[1, 0.1, 0.01, 0.001]`
- kernel: `['rbf', 'linear']`

Total combinations: 32.

## Task 2: Run GridSearchCV

- Dataset: Scikit-learn Iris dataset.
- Training samples: 105.
- Testing samples: 45.
- Train/test split: 70/30.
- Random state: 42.
- Cross-validation: 5 folds.
- Total model fits: 160.

## Task 3: Best Parameters and Evaluation

**Best parameters:**
- C: 100
- gamma: 0.01
- kernel: rbf

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 1.00 (100%) |
| Test samples | 45 |
| Correct predictions | 45 |
| Incorrect predictions | 0 |

**Confusion Matrix:**

```text
[[19  0  0]
 [ 0 13  0]
 [ 0  0 13]]
```

All 45 test samples were classified correctly.

## Files

- `gridsearch.py` - Complete GridSearchCV implementation.
- `evidence/gridsearch_output.txt` - Actual execution and evaluation output.
- `.gitignore` - Excludes Python cache and virtual environments.

## Run the Lab

```bash
source ~/lab-venv/bin/activate
python gridsearch.py
```

## Conclusion

GridSearchCV tested 32 SVM hyperparameter combinations using five-fold cross-validation. The best configuration was C=100, gamma=0.01, and the RBF kernel. The tuned model achieved 100% accuracy on the 45-sample test set.
