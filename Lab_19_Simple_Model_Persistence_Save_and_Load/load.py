import numpy as np
import joblib

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

print("===== LAB 19: LOAD SAVED MODEL =====")

iris = load_iris()
loaded_model = joblib.load("random_forest_model.joblib")

X_test = np.load("X_test.npy")
expected = np.load("expected.npy")

loaded_predictions = loaded_model.predict(X_test)
predicted_class = loaded_model.predict([X_test[0]])

print("Loaded model predicts:", iris.target_names[predicted_class[0]])
print("Predictions equal original:", np.array_equal(loaded_predictions, expected))
print(f"Loaded model accuracy: {accuracy_score(expected, loaded_predictions):.4f}")

if np.array_equal(loaded_predictions, expected):
    print("PERSISTENCE VERIFICATION: PASSED")
else:
    raise AssertionError("Loaded predictions do not match original predictions.")
