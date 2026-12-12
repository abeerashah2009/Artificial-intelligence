import numpy as np
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("===== LAB 19: TRAIN MODEL =====")

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

joblib.dump(model, "random_forest_model.joblib")
np.save("X_test.npy", X_test)
np.save("expected.npy", predictions)

print("Dataset samples:", len(X))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(f"Model accuracy: {accuracy:.4f}")
print("Original model predicts:", iris.target_names[model.predict([X_test[0]])[0]])
print("Model saved to random_forest_model.joblib")
print("Test data and expected predictions saved.")
