import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from task1 import documents

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(documents)
print("TF-IDF Features:", tfidf.get_feature_names_out())
print("TF-IDF Matrix:\n", np.round(X.toarray(), 2))
print("Shape:", X.shape)
print("Row L2 norms:", np.linalg.norm(X.toarray(), axis=1))
