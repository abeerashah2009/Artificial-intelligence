# Lab 28: Sentiment Analysis (Concept)

## Objective
Build a basic sentiment analysis model using TF-IDF and Logistic Regression.

## Dataset
- 400 synthetic movie reviews
- 200 positive and 200 negative reviews
- HTML tags and punctuation cleaned
- Lowercase text normalization

## Method
- Train/test split: 75% / 25%
- Random state: 42
- TF-IDF: max_features=5000
- Classifier: Logistic Regression (max_iter=1000)

## Results
- Training samples: 300
- Testing samples: 100
- Test accuracy: 92%
- Negative: precision 0.90, recall 0.94, F1 0.92
- Positive: precision 0.94, recall 0.90, F1 0.92
- Confusion matrix: [[47, 3], [5, 45]]
- Accuracy target above 60%: PASS

## Limitations
This is a small synthetic dataset with simple vocabulary. Real-world sentiment analysis needs larger, diverse datasets and better handling of negation, sarcasm, context, and longer reviews.

## Files
- make_data.py: generates the dataset
- explore.py: inspects the dataset
- sentiment.py: preprocesses, trains, and evaluates the model
- reviews.csv: generated dataset
- evidence/: execution and verification logs
