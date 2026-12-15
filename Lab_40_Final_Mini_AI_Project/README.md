# Lab 40: Final Mini AI Project

## Project
California Housing Price Prediction.

## Dataset
- Source: Scikit-learn California Housing.
- Total records: 20,640.
- Target: MedHouseVal.
- Missing values: 0.

## Data Preparation
- Checked and cleaned missing values.
- Created BedroomRatio feature.
- Train/test split: 80/20.
- StandardScaler fitted on training data only.

## Model
RandomForestRegressor:
- 100 estimators.
- Random state: 42.

## Results
- Training rows: 16,512.
- Testing rows: 4,128.
- RMSE: 0.506.
- Top features: MedInc, AveOccup, Latitude.

## Conclusion
The model achieved an RMSE of 0.506, below the required 0.6 target. MedInc was the most important feature.

## Files
- project.py: Complete ML pipeline.
- report.md: Model report.
- requirements.txt: Dependencies.
- evidence/: Execution and environment evidence.

Dataset can be regenerated using sklearn's fetch_california_housing.
