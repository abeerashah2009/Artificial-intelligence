# Project: House Price Prediction

## Data Overview
- Source: California Housing dataset (scikit-learn).
- Rows: 20640, target: MedHouseVal (units of $100,000).
- Key Features: MedInc, AveOccup, Latitude

## Methodology
- Missing values found: 0; numeric columns filled with mean.
- Feature engineering: BedroomRatio.
- StandardScaler fitted on training data only.

## Model Selection
- Random Forest Regressor, 100 trees, random_state=42.

## Results
- RMSE on test data: 0.506
- Top features: MedInc, AveOccup, Latitude

## Conclusion
- RMSE corresponds to approximately $50,565.
- Further improvements: hyperparameter tuning and gradient boosting.
