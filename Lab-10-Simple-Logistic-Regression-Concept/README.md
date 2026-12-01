Lab 10: Simple Logistic Regression Concept

Objective:
To understand and implement binary Logistic Regression using Python.

Task 1: Load Dataset
- Created a dataset using Study Hours and Pass/Fail.
- Loaded the dataset using Pandas.
- Checked dataset information.
- Checked missing values.
- Visualized the dataset using a scatter plot.
- Saved dataset output and plot as evidence.

Task 2: Train Logistic Regression Model
- Separated input feature and target variable.
- Split dataset into training and testing sets.
- Used 60% training data and 40% testing data.
- Applied stratified sampling.
- Trained Logistic Regression using Scikit-learn.
- Generated predictions.
- Evaluated model accuracy.
- Created a confusion matrix.
- Interpreted model coefficient and intercept.
- Calculated decision boundary.
- Visualized the Logistic Regression probability curve.

Dataset:
- Study Hours: 1 to 10
- Pass/Fail: 0 and 1
- 0 = Fail
- 1 = Pass

Libraries:
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

Model Settings:
- LogisticRegression(C=1.0, max_iter=1000)
- test_size=0.4
- stratify=y
- random_state=42

Results:
- Accuracy: 100%
- Confusion Matrix:
  [[2, 0],
   [0, 2]]
- Coefficient: 0.9760
- Intercept: -4.1941
- Decision Boundary: 4.30 study hours

Conclusion:
The Logistic Regression model successfully classified the Pass/Fail dataset.
The positive coefficient indicates that passing probability increases with study hours.
The decision boundary is between 4 and 5 study hours.

Files:
- logreg.py
- data.png
- pass_fail.png

Evidence:
- Task-01-Load-Dataset/evidence/
- Task-02-Train-Model/evidence/
