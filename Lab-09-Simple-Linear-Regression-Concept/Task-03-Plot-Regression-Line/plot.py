import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "Size": [1500, 1600, 1700, 1800, 1900, 2000, 2100],
    "Price": [250000, 270000, 290000, 310000, 330000, 350000, 370000]
})

X = df[["Size"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

predictions = model.predict(X)
residuals = y - predictions
max_residual = residuals.abs().max()

plt.figure(figsize=(8, 6))
plt.scatter(X["Size"], y, color="blue", label="Actual House Prices")
plt.plot(X["Size"], predictions, color="red", linewidth=2, label="Regression Line")
plt.xlabel("Size (sq ft)")
plt.ylabel("Price (USD)")
plt.title("Simple Linear Regression: House Size vs Price")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Task-03-Plot-Regression-Line/regression.png", dpi=100)

print("===== REGRESSION VISUALIZATION =====")
print(f"Slope: {model.coef_[0]:.1f}")
print(f"Intercept: {model.intercept_:.1f}")
print(f"R-squared: {model.score(X, y):.1f}")
print(f"Maximum absolute residual: {max_residual:.10f}")
print("Graph saved: regression.png")

print("\n===== INTERPRETATION =====")
print("The points lie on the fitted regression line.")
print("The slope represents the predicted price increase per square foot.")
print("The intercept is the predicted price at zero square feet.")
