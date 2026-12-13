# Lab 27: Introduction to Natural Language Processing (NLP)

## Objectives
- Understand NLP fundamentals.
- Load and process text datasets.
- Perform word tokenization.
- Analyze word frequency distributions.
- Understand stopword removal.

## Environment
- Ubuntu 24.04.5 LTS
- Python 3.12
- NLTK 3.9.1

## Task 1: Dataset Loading
- Dataset: NLTK Movie Reviews
- Total documents: 2000
- Categories: Positive and Negative
- Dataset downloaded successfully.

## Task 2: Text Tokenization
- Used NLTK word_tokenize().
- Processed the first movie review.
- Total tokens: 841
- First 10 tokens:
  plot, :, two, teen, couples, go, to, a, church, party

## Task 3: Word Frequency
- Used FreqDist().
- Converted words to lowercase.
- Removed punctuation and non-alphabetic tokens.
- Removed English stopwords.
- Clean words: 318
- Stopwords and punctuation removed: 523

### Top 10 Words
1. movie - 6
2. film - 6
3. pretty - 5
4. make - 5
5. teen - 4
6. get - 3
7. one - 3
8. even - 3
9. like - 3
10. two - 2

## Discussion
Common words such as movie and film describe the review's subject. Stopword removal eliminates frequent words such as "the", "to", and "a", allowing meaningful terms to become more visible.

## Evidence
- evidence/nlp_results.log
- evidence/verification.txt

## Run Instructions
1. Create and activate virtual environment.
2. Install dependencies:
   pip install -r requirements.txt
3. Download required NLTK resources by running:
   python nlp_lab.py

## Conclusion
Successfully loaded 2000 movie reviews, tokenized raw text, and calculated word frequencies using NLTK. This demonstrates essential NLP preprocessing techniques used in sentiment analysis and text classification.
