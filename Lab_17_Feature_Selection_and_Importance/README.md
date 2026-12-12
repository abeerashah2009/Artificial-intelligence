# Lab 17: Feature Selection and Importance

## Objective

Explore feature selection and feature importance using a Random Forest classifier. Rank features, remove low-importance features at different thresholds, and compare model accuracy.

## Environment

- OS: Ubuntu 24.04
- Python: 3.12
- scikit-learn: 1.5.2
- pandas: 2.2.3
- matplotlib: 3.9.2

## Dataset

Used the built-in Breast Cancer Wisconsin dataset from `sklearn.datasets.load_breast_cancer(as_frame=True)`.

- Total records: 569
- Original features: 30
- Train/test split: 80% / 20%
- Random state: 42

## Implementation

1. Loaded the breast cancer dataset.
2. Split the data into training and testing sets.
3. Trained a `RandomForestClassifier(random_state=42)`.
4. Ranked features using `feature_importances_`.
5. Displayed the top five features.
6. Generated and saved the feature-importance chart as `importances.png`.
7. Removed features below thresholds of 0.01, 0.02, and 0.03.
8. Trained and evaluated a separate Random Forest model for each reduced feature set.

## Top Five Important Features

| Feature | Importance |
|---|---:|
| worst area | 0.153892 |
| worst concave points | 0.144663 |
| mean concave points | 0.106210 |
| worst radius | 0.077987 |
| mean concavity | 0.068001 |

## Model Results

Original model accuracy using all 30 features: **96.49%**

| Importance threshold | Features removed | Features retained | Reduced accuracy | Accuracy change |
|---:|---:|---:|---:|---:|
| 0.01 | 11 | 19 | 96.49% | +0.00% |
| 0.02 | 16 | 14 | 95.61% | -0.88% |
| 0.03 | 20 | 10 | 95.61% | -0.88% |

## Findings

- The 0.01 threshold reduced the feature count from 30 to 19 without reducing test accuracy.
- The 0.02 threshold retained 14 features and produced 95.61% accuracy.
- The 0.03 threshold retained 10 features and also produced 95.61% accuracy.
- `worst area` was the highest-ranked feature in the Random Forest model.

The 0.01 threshold provided the best balance in this experiment between reducing features and preserving model accuracy.

## Project Files

- `feature_selection.py` — complete feature selection and evaluation program.
- `evidence/task_results.txt` — actual execution output and model results.
- `importances.png` — generated feature-importance chart.
- `requirements.txt` — required Python packages.
- `.gitignore` — excludes the virtual environment and generated Python cache files.

## Conclusion

This lab demonstrated how Random Forest feature importance can support feature selection. Testing multiple thresholds showed how reducing the number of input features can affect model accuracy. The 0.01 threshold achieved the same accuracy as the original model with fewer features.
