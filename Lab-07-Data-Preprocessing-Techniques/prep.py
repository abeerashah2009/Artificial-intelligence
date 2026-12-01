import pandas as pd

# Task 1: Handle missing data
df = pd.read_csv('sample_data.csv')

print("Null counts before:")
print(df.isnull().sum())

# Drop rows containing any missing value
df_dropped = df.dropna()
print("\nRows after dropna:", len(df_dropped))
print(df_dropped.head())

# Fill numeric missing values with the mean
df_filled = df.fillna(df.mean(numeric_only=True))

# Fill missing categorical values
df_filled['categorical_column'] = (
    df_filled['categorical_column'].fillna('Unknown')
)

print("\nNull counts after:")
print(df_filled.isnull().sum())
print("\nFilled dataset:")
print(df_filled)

# Task 2: Min-Max scaling
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df_filled['normalized_column'] = scaler.fit_transform(
    df_filled[['numeric_column']]
)

print("\nNormalized column:")
print(df_filled[['numeric_column', 'normalized_column']].head())
print(
    "min:", df_filled['normalized_column'].min(),
    "max:", df_filled['normalized_column'].max()
)

# Task 3: One-Hot Encoding
df_encoded = pd.get_dummies(
    df_filled,
    columns=['categorical_column'],
    dtype=int
)

print("\nEncoded columns:", list(df_encoded.columns))
print(df_encoded.head())

print("\nUnknown category rows:")
print(
    df_encoded.loc[
        df_encoded['categorical_column_Unknown'] == 1
    ]
)
