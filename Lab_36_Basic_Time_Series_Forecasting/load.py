import pandas as pd

df = pd.read_csv(
    "daily_temperatures.csv",
    parse_dates=["Date"],
    index_col="Date"
).asfreq("D")

print("Loaded time series successfully")
print("Shape:", df.shape)
print("Frequency:", df.index.freq)
print(df.head())
print(df.tail())
print("Missing values:", df.isna().sum().to_dict())
