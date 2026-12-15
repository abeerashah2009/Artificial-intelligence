from sklearn.svm import SVC
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

# Task 1: Define the hyperparameter grid
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf', 'linear']
}

# Task 2: Load and split the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Configure and run GridSearchCV
grid = GridSearchCV(SVC(), param_grid, refit=True, verbose=1)
grid.fit(X_train, y_train)

# Task 3: Display best parameters
print("Best Parameters found:", grid.best_params_)

# Evaluate the tuned model
grid_predictions = grid.predict(X_test)

print("Classification Report:\n", classification_report(
    y_test, grid_predictions
))
print("Confusion Matrix:\n", confusion_matrix(
    y_test, grid_predictions
))
