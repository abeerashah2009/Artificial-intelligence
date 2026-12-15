# Lab 36: Basic Time Series Forecasting

## Objectives
- Understand time series data and daily frequency.
- Generate and inspect a time series dataset.
- Perform chronological train/test splitting.
- Build ARIMA and Linear Regression forecasting models.
- Evaluate forecasts using Mean Squared Error (MSE).

## Task 1: Dataset
Generated synthetic daily temperature data from 2020-01-01 to 2023-12-31.
- Total observations: 1,461
- Random seed: 42
- Components: trend, yearly seasonality, and Gaussian noise.
- Missing values: 0

## Task 2: Visualization and Data Split
Created `temperature.png` to visualize the complete time series.

Chronological split without shuffling:
- Training: 2020–2022 (1,096 records)
- Testing: 2023 (365 records)

## Task 3: Forecasting Models

### ARIMA(5,1,0)
- Test MSE: 50.7940
- Forecast chart: `arima_forecast.png`

### Linear Regression
- Feature: sequential day index
- Test MSE: 65.1480
- Forecast chart: `lr_forecast.png`

### Model Comparison
ARIMA achieved the lower test MSE and performed better on this test dataset.

## Project Files
- `make_data.py`: Generate the temperature dataset.
- `load.py`: Load and inspect the time series.
- `plot_data.py`: Plot the complete time series.
- `split.py`: Perform chronological train/test split.
- `forecast.py`: Train and evaluate both forecasting models.
- `daily_temperatures.csv`: Generated dataset.
- `temperature.png`: Complete time series chart.
- `arima_forecast.png`: ARIMA forecast chart.
- `lr_forecast.png`: Linear Regression forecast chart.
- `forecast_comparison.csv`: Model MSE comparison.
- `evidence/time_series_run.txt`: Execution evidence.

## Run Instructions
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python make_data.py
python load.py
python plot_data.py
python split.py
python forecast.py
