import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Task 1: Load and split the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print('===== TASK 1: DATASET =====')
print('Dataset:', iris.DESCR.splitlines()[0])
print('Train shape:', X_train.shape, 'Test shape:', X_test.shape)

# Task 2: Train KNN classifier
print('\n===== TASK 2: KNN CLASSIFIER =====')
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

initial_accuracy = knn.score(X_test, y_test)
print('Test accuracy with k=3:', round(initial_accuracy, 4))

# Task 3: Evaluate different k values
def evaluate_k(k_values):
    accuracies = []
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracies.append(accuracy_score(y_test, y_pred))
    return accuracies

print('\n===== TASK 3: COMPARE K VALUES =====')
k_values = list(range(1, 16))
accuracies = evaluate_k(k_values)

for k, acc in zip(k_values, accuracies):
    print(f'k={k:2d}  accuracy={acc:.4f}')

plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker='o')
plt.xlabel('Number of Neighbors k')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy for Different k Values')
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.savefig('knn_accuracy.png')

best_index = int(np.argmax(accuracies))
print('\nPlot saved to knn_accuracy.png')
print(f'Best k = {k_values[best_index]}, accuracy = {accuracies[best_index]:.4f}')
