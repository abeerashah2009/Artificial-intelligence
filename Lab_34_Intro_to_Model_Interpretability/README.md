# Lab 34: Intro to Model Interpretability

## Objectives
- Understand model interpretability.
- Learn SHAP and LIME techniques.
- Explain Random Forest predictions using SHAP.

## Task 1: Model Interpretability
Model interpretability explains how a machine learning model makes predictions.

Importance:
- Trust: Makes predictions easier to understand.
- Debugging: Helps identify features causing unexpected results.
- Compliance: Supports transparency and accountability.

SHAP explains feature contributions using Shapley values.
LIME explains individual predictions using a simpler local model.

## Task 2: Random Forest Model
Dataset: Iris
Algorithm: RandomForestClassifier
Estimators: 100
Random state: 42
Test size: 30%

Test samples: 45
Accuracy: 100%

## Task 3: SHAP Explanation
SHAP TreeExplainer was used to explain model predictions.

Feature importance:
- Petal width: 0.207417
- Petal length: 0.202350
- Sepal length: 0.046702
- Sepal width: 0.014223

Individual sample:
- Sample index: 0
- Actual class: versicolor
- Predicted class: versicolor

Sample features:
- Sepal length: 6.1
- Sepal width: 2.8
- Petal length: 4.7
- Petal width: 1.2

Generated plots:
- shap_feature_importance.png
- shap_sample_explanation.png

## Conclusion
The Random Forest model achieved 100% accuracy on the test dataset. SHAP identified petal width and petal length as the most influential features and helped explain an individual prediction.

## Run
python interpretability.py

## Evidence
Execution output: evidence/interpretability_run.txt
