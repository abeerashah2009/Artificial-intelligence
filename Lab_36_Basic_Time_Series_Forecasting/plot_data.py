import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("daily_temperatures.csv", parse_dates=["Date"])

plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df["Temperature"])
plt.title("Daily Temperature Time Series (2020–2023)")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.grid(True)
plt.tight_layout()
plt.savefig("temperature.png", dpi=100)
plt.close()

print("Saved temperature.png")
