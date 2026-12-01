import pandas as pd

data = {
    "Size": [1500, 1600, 1700, 1800, 1900, 2000, 2100],
    "Price": [250000, 270000, 290000, 310000, 330000, 350000, 370000]
}

df = pd.DataFrame(data)

print("===== HOUSE SIZE AND PRICE DATASET =====")
print(df)

print("\n===== MISSING VALUE CHECK =====")
print(df.isna().sum())

print("\n===== DATASET INFORMATION =====")
print(df.info())
