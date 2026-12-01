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

coefficient = model.coef_[0]
intercept = model.intercept_
r_squared = model.score(X, y)

new_house = pd.DataFrame({"Size": [2200]})
prediction = model.predict(new_house)[0]

print("===== LINEAR REGRESSION RESULTS =====")
print(f"Coefficient (Slope): {coefficient:.1f}")
print(f"Intercept: {intercept:.1f}")
print(f"R-squared: {r_squared:.1f}")
print(f"Predicted price for 2200 sqft: {prediction:.1f}")

print("\n===== INTERPRETATION =====")
print(f"Each additional square foot increases predicted price by ${coefficient:.0f}.")
print(f"The model predicts ${prediction:,.0f} for a 2200 sqft house.")
