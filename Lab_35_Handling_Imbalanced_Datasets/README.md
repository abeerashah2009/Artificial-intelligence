# Lab 35: Handling Imbalanced Datasets

## Objectives
- Understand imbalanced datasets.
- Learn oversampling using SMOTE.
- Compare model performance before and after balancing.

## Task 1: Load Imbalanced Dataset

Dataset: Synthetic fraud detection dataset.
Total samples: 1000

Original class distribution:
- Class 0: 990
- Class 1: 10

The dataset is highly imbalanced, with class 1 representing the minority.

## Task 2: Apply SMOTE

Technique: Synthetic Minority Over-sampling Technique (SMOTE).

Training data before SMOTE:
- Class 0: 693
- Class 1: 7

Training data after SMOTE:
- Class 0: 693
- Class 1: 693

SMOTE was applied only to training data to prevent data leakage.

## Task 3: Model Performance Comparison

Algorithm: Logistic Regression.

Test samples: 300

Before SMOTE:
- Accuracy: 99.33%
- Minority precision: 1.00
- Minority recall: 0.33
- Minority F1-score: 0.50

After SMOTE:
- Accuracy: 100%
- Minority precision: 1.00
- Minority recall: 1.00
- Minority F1-score: 1.00

## Results

SMOTE improved minority-class recall from 0.33 to 1.00.

The model detected all 3 minority-class test samples after balancing.

The same untouched test dataset was used for both evaluations.

## Conclusion

This lab demonstrated how imbalanced datasets can affect machine learning performance. SMOTE balanced the training dataset and improved minority-class recall and F1-score.

## Files
- imbalance.py: Complete lab implementation.
- smote_comparison.csv: Performance comparison.
- evidence/imbalance_run.txt: Execution evidence.

## Run
python imbalance.py
