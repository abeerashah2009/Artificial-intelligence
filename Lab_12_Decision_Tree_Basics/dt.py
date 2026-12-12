import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train Decision Tree
clf = DecisionTreeClassifier(random_state=0)
clf.fit(X_train, y_train)

# Evaluate model
train_accuracy = clf.score(X_train, y_train)
test_accuracy = clf.score(X_test, y_test)

print("===== TASK 1: MODEL EVALUATION =====")
print(f"Training accuracy: {train_accuracy:.2f}")
print(f"Test accuracy: {test_accuracy:.2f}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Dataset features: {list(iris.feature_names)}")

# TASK 2.1: Text-based tree visualization
from sklearn import tree

print("\n===== TASK 2.1: DECISION TREE TEXT =====")
text_representation = tree.export_text(
    clf, feature_names=iris.feature_names
)
print(text_representation)

# TASK 2.2: Graphviz visualization
import graphviz

dot_data = tree.export_graphviz(
    clf,
    out_file=None,
    feature_names=iris.feature_names,
    class_names=list(iris.target_names),
    filled=True,
    rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)
graph.render("iris_tree", format="png", cleanup=True)

print("Graphviz tree saved as iris_tree.png")

# TASK 3: Feature importance analysis
print("\n===== TASK 3: FEATURE IMPORTANCES =====")

feature_importances = clf.feature_importances_

for feature, importance in zip(iris.feature_names, feature_importances):
    print(f"Feature: {feature}, Importance: {importance:.2f}")

print(f"Sum of importances: {feature_importances.sum():.2f}")

print("\n===== FEATURE IMPORTANCE INTERPRETATION =====")
print("Higher importance means the feature contributes more to the tree's decisions.")
print("Petal measurements are expected to be the most influential features.")
