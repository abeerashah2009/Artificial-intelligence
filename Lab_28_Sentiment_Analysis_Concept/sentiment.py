import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("===== TASK 1: PREPROCESSING =====")
df = pd.read_csv("reviews.csv")

def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower()

df["review"] = df["review"].apply(clean_text)
print("Dataset shape:", df.shape)
print("Cleaned samples:")
print(df["review"].head(3).to_string(index=False))

print("\n===== TASK 2: TRAINING =====")
X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
print("Model: Logistic Regression")
print("Features:", X_train_vec.shape[1])

print("\n===== TASK 3: EVALUATION =====")
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Target (>0.60):", "PASS" if accuracy > 0.60 else "FAIL")
