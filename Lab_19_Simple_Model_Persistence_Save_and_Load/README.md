# Lab 19: Simple Model Persistence (Save & Load)

## Overview
This lab demonstrates how to train a machine learning model, save it to disk using `joblib`, and load it in a separate Python process to make predictions.

## Objectives
- Understand model persistence.
- Train a Random Forest classifier using the Iris dataset.
- Save and load a trained model with `joblib`.
- Verify that loaded-model predictions match the original predictions.

## Environment
- OS: Ubuntu 24.04.5 LTS
- Python: 3.12.3
- NumPy: 1.26.4
- scikit-learn: 1.5.2
- joblib: 1.4.2

## Task 1: Train the Model
- Dataset: Iris
- Total samples: 150
- Training samples: 120
- Testing samples: 30
- Algorithm: RandomForestClassifier
- Estimators: 100
- Random state: 42
- Test accuracy: **1.0000**

## Task 2: Save the Model
The trained model was saved using `joblib.dump()` as:

`random_forest_model.joblib`

The test dataset and original predictions were also saved for comparison:
- `X_test.npy`
- `expected.npy`

The saved model file was verified on disk.

## Task 3: Load the Model and Predict
A separate Python process loaded the saved model using `joblib.load()`.

Actual verification results:

| Check | Result |
|---|---|
| Original model prediction | versicolor |
| Loaded model prediction | versicolor |
| Predictions equal original | True |
| Loaded model accuracy | 1.0000 |
| Persistence verification | PASSED |

## Project Files
- `train.py` — trains and saves the model.
- `load.py` — loads the saved model and verifies predictions.
- `random_forest_model.joblib` — trained model artifact (generated locally).
- `X_test.npy` — saved test data (generated locally).
- `expected.npy` — original predictions (generated locally).
- `evidence/train_results.txt` — actual training output.
- `evidence/load_results.txt` — actual loading and verification output.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes virtual environments and generated artifacts.

## Conclusion
The Iris Random Forest model was trained, saved, and successfully loaded in a separate Python process. The loaded model produced exactly the same predictions as the original model, confirming successful model persistence.

**Lab 19 status: All three tasks executed and persistence verification passed.**
