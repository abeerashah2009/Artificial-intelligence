import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

df = pd.read_csv(
    "daily_temperatures.csv",
    parse_dates=["Date"],
    index_col="Date"
).asfreq("D")

train = df.loc["2020-01-01":"2022-12-31"]
test = df.loc["2023-01-01":"2023-12-31"]

print("Training records:", len(train))
print("Testing records:", len(test))

# ARIMA forecasting
print("\nFitting ARIMA(5,1,0)...")
arima = ARIMA(train["Temperature"], order=(5, 1, 0))
arima_fit = arima.fit()
arima_forecast = arima_fit.forecast(steps=len(test))

arima_mse = mean_squared_error(test["Temperature"], arima_forecast)

plt.figure(figsize=(12, 6))
plt.plot(test.index, test["Temperature"], label="Actual")
plt.plot(test.index, arima_forecast, label="ARIMA Forecast")
plt.title("ARIMA(5,1,0) Temperature Forecast")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("arima_forecast.png", dpi=100)
plt.close()

print("ARIMA MSE:", round(arima_mse, 4))

# Linear Regression forecasting
print("\nFitting Linear Regression...")
X_train = np.arange(len(train)).reshape(-1, 1)
X_test = np.arange(len(train), len(train) + len(test)).reshape(-1, 1)

lr = LinearRegression()
lr.fit(X_train, train["Temperature"])
lr_forecast = lr.predict(X_test)

lr_mse = mean_squared_error(test["Temperature"], lr_forecast)

plt.figure(figsize=(12, 6))
plt.plot(test.index, test["Temperature"], label="Actual")
plt.plot(test.index, lr_forecast, label="Linear Regression Forecast")
plt.title("Linear Regression Temperature Forecast")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lr_forecast.png", dpi=100)
plt.close()

print("Linear Regression MSE:", round(lr_mse, 4))

results = pd.DataFrame({
    "Model": ["ARIMA(5,1,0)", "Linear Regression"],
    "MSE": [arima_mse, lr_mse]
})
results.to_csv("forecast_comparison.csv", index=False)

print("\nForecast comparison:")
print(results.to_string(index=False))
print("\nSaved: arima_forecast.png, lr_forecast.png, forecast_comparison.csv")
