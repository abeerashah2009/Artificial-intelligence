import nltk
from nltk.corpus import movie_reviews, stopwords
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist

print("===== TASK 1: DATASET =====")
for pkg in ["movie_reviews", "punkt_tab", "stopwords"]:
    nltk.download(pkg, quiet=True)

documents = [
    (list(movie_reviews.words(fileid)), category, fileid)
    for category in movie_reviews.categories()
    for fileid in movie_reviews.fileids(category)
]
print("Total documents:", len(documents))
print("Categories:", movie_reviews.categories())

print("\n===== TASK 2: TOKENIZATION =====")
raw_text = movie_reviews.raw(documents[0][2])
tokens = word_tokenize(raw_text)
print("First 10 tokens:", tokens[:10])
print("Total tokens:", len(tokens))

print("\n===== TASK 3: WORD FREQUENCY =====")
stop = set(stopwords.words("english"))
clean = [
    t.lower() for t in tokens
    if t.isalpha() and t.lower() not in stop
]
fdist = FreqDist(clean)
print("Top 10 words:", fdist.most_common(10))
print("Clean words:", len(clean))
print("Stopwords removed:", len(tokens) - len(clean))
