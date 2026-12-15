import pandas as pd

df = pd.read_csv(
    "daily_temperatures.csv",
    parse_dates=["Date"],
    index_col="Date"
).asfreq("D")

train = df.loc["2020-01-01":"2022-12-31"]
test = df.loc["2023-01-01":"2023-12-31"]

print("Training period:", train.index.min(), "to", train.index.max())
print("Training records:", len(train))
print("Testing period:", test.index.min(), "to", test.index.max())
print("Testing records:", len(test))
print("Chronological split: no shuffle")
