
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Task 1.1: Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("===== TASK 1.1: DATASET SPLIT =====")
print("Train size:", len(X_train), "Validation size:", len(X_val))

# Task 1.2: Train an unrestricted Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)
val_score = model.score(X_val, y_val)

print("\n===== TASK 1.2: BASIC DECISION TREE =====")
print(f"Training Score: {train_score:.3f}")
print(f"Validation Score: {val_score:.3f}")

# Task 2: Adjust maximum tree depth
depth_range = range(1, 10)
train_scores = []
val_scores = []

for depth in depth_range:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    train_scores.append(model.score(X_train, y_train))
    val_scores.append(model.score(X_val, y_val))

print("\n===== TASK 2: MODEL COMPLEXITY =====")
print("Depth  Train   Val")

for depth, train, val in zip(depth_range, train_scores, val_scores):
    print(f"{depth:5d}  {train:.3f}  {val:.3f}")

# Identify the first depth achieving perfect training accuracy
perfect_depths = [
    depth for depth, score in zip(depth_range, train_scores)
    if score == 1.0
]

if perfect_depths:
    print("\nFirst depth with training score 1.0:", perfect_depths[0])
else:
    print("\nTraining score did not reach 1.0 in tested depths.")

# Task 3: Analyze underfitting and overfitting
print("\n===== TASK 3: PERFORMANCE ANALYSIS =====")
print(f"Depth 1 training score: {train_scores[0]:.3f}")
print(f"Depth 1 validation score: {val_scores[0]:.3f}")

best_index = int(np.argmax(val_scores))
print(f"Best validation depth: {best_index + 1}")
print(f"Best validation score: {val_scores[best_index]:.3f}")

for depth, train, val in zip(depth_range, train_scores, val_scores):
    if train < 0.85 and val < 0.85:
        interpretation = "Possible underfitting"
    elif train > val + 0.05:
        interpretation = "Possible overfitting"
    else:
        interpretation = "Good generalization"
    print(f"Depth {depth}: {interpretation}")

# Save performance plot
plt.figure(figsize=(8, 5))
plt.plot(depth_range, train_scores, marker="o", label="Training Score")
plt.plot(depth_range, val_scores, marker="s", label="Validation Score")
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy Score")
plt.title("Decision Tree Performance vs. Maximum Depth")
plt.xticks(list(depth_range))
plt.ylim(0.5, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("depth.png", dpi=120)

print("\nPlot saved successfully: depth.png")
