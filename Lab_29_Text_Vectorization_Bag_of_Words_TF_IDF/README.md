# Lab 29: Text Vectorization (Bag-of-Words, TF-IDF)

## Objectives
- Understand text vectorization.
- Implement Bag-of-Words and TF-IDF.
- Compare both using Multinomial Naive Bayes.

## Environment
- Ubuntu 24.04
- Python 3.12.3
- scikit-learn 1.5.2
- pandas 2.2.3

## Task 1: Bag-of-Words
- Implemented CountVectorizer.
- Vocabulary size: 12
- Matrix shape: (4, 12)

## Task 2: TF-IDF
- Implemented TfidfVectorizer.
- Matrix shape: (4, 12)
- All row L2 norms approximately 1.0.

## Task 3: Classifier Comparison
- Dataset: 16 labelled sentences.
- Training: 12 samples.
- Testing: 4 samples.
- Vectorizer vocabularies: 44 features each.
- Bag-of-Words accuracy: 0.25 (25%).
- TF-IDF accuracy: 0.25 (25%).

The small test set contains only four samples, so each prediction changes accuracy by 25 percentage points. These results are illustrative, not a reliable performance comparison.

## Conclusion
Bag-of-Words represents word counts. TF-IDF weights words according to their importance across documents. Both techniques convert text into numerical features for machine learning.

## Files
- task1.py: Bag-of-Words implementation.
- task2.py: TF-IDF implementation.
- task3.py: classifier comparison.
- evidence/: execution and verification logs.
