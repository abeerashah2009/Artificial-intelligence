import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Task 2: Load and clean
df = pd.read_csv("housing.csv")
print("Dataset shape:", df.shape)
missing = int(df.isnull().sum().sum())
print("Missing values:", missing)
df = df.fillna(df.mean(numeric_only=True))

# Task 3: Feature engineering
df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"]
print("BedroomRatio created")

# Task 4: Split and scale
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Train rows:", len(X_train), "Test rows:", len(X_test))

# Task 5: Evaluation and interpretation
predictions = model.predict(X_test)
rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
print(f"Root Mean Squared Error: {rmse:.3f}")

importances = pd.Series(
    model.feature_importances_, index=X.columns
).sort_values(ascending=False)
print("Top features:")
print(importances.head(3).to_string())
top = ", ".join(importances.index[:3])

report = f"""# Project: House Price Prediction

## Data Overview
- Source: California Housing dataset (scikit-learn).
- Rows: {len(df)}, target: MedHouseVal (units of $100,000).
- Key Features: {top}

## Methodology
- Missing values found: {missing}; numeric columns filled with mean.
- Feature engineering: BedroomRatio.
- StandardScaler fitted on training data only.

## Model Selection
- Random Forest Regressor, 100 trees, random_state=42.

## Results
- RMSE on test data: {rmse:.3f}
- Top features: {top}

## Conclusion
- RMSE corresponds to approximately ${rmse*100000:,.0f}.
- Further improvements: hyperparameter tuning and gradient boosting.
"""
with open("report.md", "w") as f:
    f.write(report)
print("Report created: report.md")
