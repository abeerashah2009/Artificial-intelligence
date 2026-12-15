# Lab 39: Introduction to Ensemble Methods

## Objectives
- Understand Bagging and Boosting.
- Train Random Forest and Gradient Boosting models.
- Compare ensemble models with a Decision Tree.

## Dataset
Iris dataset from Scikit-learn.
- Train/test split: 70% / 30%
- Random state: 42
- Cross-validation: 5 folds

## Results

| Model | Test Accuracy | 5-Fold CV |
|---|---:|---:|
| Random Forest | 1.000 | 0.967 |
| Decision Tree | 1.000 | 0.953 |
| Gradient Boosting | 1.000 | 0.960 |

## Concepts
- Bagging trains multiple models and combines their predictions.
- Boosting trains models sequentially to improve errors.
- Random Forest uses bagging.
- Gradient Boosting uses boosting.

## Files
- `ensemble.py`: Model training and evaluation.
- `requirements.txt`: Python dependencies.
- `evidence/`: Environment and execution results.

## Conclusion
All three models achieved 100% test accuracy. Random Forest achieved the highest 5-fold cross-validation score of 0.967.
