import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

documents = [
'I love machine learning.',
'Machine learning is amazing.',
'I love creating machine learning models.',
'Models are crucial for predictive analytics.'
]
vectorizer = CountVectorizer()
X_bow = vectorizer.fit_transform(documents)
print("Feature Names:", vectorizer.get_feature_names_out())
print("Bag-of-Words Matrix:\n", X_bow.toarray())
print("Shape:", X_bow.shape)
print(pd.DataFrame(X_bow.toarray(), columns=vectorizer.get_feature_names_out()))
