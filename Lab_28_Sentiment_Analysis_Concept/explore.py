import pandas as pd

df = pd.read_csv("reviews.csv")
print(df.head())
print("Shape:", df.shape)
print("Sentiment counts:")
print(df["sentiment"].value_counts())
