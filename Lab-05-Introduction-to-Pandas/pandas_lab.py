import pandas as pd

# Task 1: Load CSV into a DataFrame
df = pd.read_csv("data.csv")
print("Shape before dropna:", df.shape)

# Task 2: View rows and basic statistics
print("\nFirst five rows:")
print(df.head())

print("\nBasic statistics:")
print(df.describe())

# Task 3: Identify and remove missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

df_cleaned = df.dropna()
print("\nShape after dropna:", df_cleaned.shape)

print("\nMissing values after cleaning:")
print(df_cleaned.isnull().sum())
