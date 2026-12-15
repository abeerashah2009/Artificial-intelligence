import os
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Classification report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
explanation = explainer(X_test)

print("SHAP values type:", type(shap_values).__name__)
print("SHAP explanation shape:", explanation.values.shape)

# Global feature importance for class 0
if explanation.values.ndim == 3:
    class_explanation = explanation[:, :, 0]
else:
    class_explanation = explanation

shap.plots.bar(class_explanation, show=False)
plt.savefig("shap_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# Explain test sample index 0 for its predicted class
sample_index = 0
predicted_class = int(model.predict(X_test.iloc[[sample_index]])[0])

if explanation.values.ndim == 3:
    sample_explanation = explanation[sample_index, :, predicted_class]
else:
    sample_explanation = explanation[sample_index]

shap.plots.waterfall(sample_explanation, show=False)
plt.savefig("shap_sample_explanation.png", dpi=150, bbox_inches="tight")
plt.close()

# Save mean absolute SHAP importance
importance = np.abs(class_explanation.values).mean(axis=0)
pd.DataFrame({
    "feature": X.columns,
    "mean_absolute_shap": importance
}).sort_values("mean_absolute_shap", ascending=False).to_csv(
    "shap_feature_importance.csv", index=False
)

print("Sample index:", sample_index)
print("Actual class:", iris.target_names[y_test[sample_index]])
print("Predicted class:", iris.target_names[predicted_class])
print("Sample features:")
print(X_test.iloc[sample_index])
print("Feature importance:")
print(pd.read_csv("shap_feature_importance.csv").to_string(index=False))
print("Saved: shap_feature_importance.png")
print("Saved: shap_sample_explanation.png")
