import numpy as np
import pandas as pd

np.random.seed(42)

dates = pd.date_range("2020-01-01", "2023-12-31", freq="D")
trend = np.linspace(15, 20, len(dates))
seasonality = 10 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
noise = np.random.normal(0, 2, len(dates))

df = pd.DataFrame({
    "Date": dates,
    "Temperature": trend + seasonality + noise
})

df.to_csv("daily_temperatures.csv", index=False)
print("Dataset created:", len(df), "records")
print(df.head())
print("CSV lines:", sum(1 for _ in open("daily_temperatures.csv")))
