# Lab 38: Deploying a Model Locally (Flask)

## Objectives
- Deploy a machine learning model using Flask.
- Train and save an Iris classification model.
- Create a prediction API and HTML input form.
- Test the application using curl.

## Environment
- Ubuntu 24.04
- Python 3.12.3
- Flask 3.0.3
- Scikit-learn 1.5.1
- Joblib 1.6.0
- Streamlit 1.38.0

## Implementation
- Trained Logistic Regression using the Iris dataset.
- Saved the trained model as model.joblib.
- Created a Flask home page.
- Implemented a JSON /predict endpoint.
- Implemented a /predict-form HTML input route.
- Added input validation and HTTP 400 error handling.

## Results
- Training samples: 150
- Training accuracy: 97.3%
- Valid JSON prediction: [0]
- Invalid JSON input: HTTP 400
- Valid form prediction: [2]
- Invalid form input: HTTP 400

## Evidence
See the evidence directory for environment details,
model training results, API tests, and form tests.

## Conclusion
Successfully trained and deployed an Iris classification
model locally using Flask. Tested model predictions and
input validation through curl without requiring a browser.
