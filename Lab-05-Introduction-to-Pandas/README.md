# Lab 05 - Introduction to Pandas

## Objectives
- Understand basic Pandas operations.
- Load CSV data into a DataFrame.
- Analyze data using built-in functions.
- Clean data by removing missing values.

## Environment
- OS: Ubuntu 24.04
- Python: 3.12.3
- Pandas: 2.2.3
- NumPy: 2.1.3
- Matplotlib: 3.9.2
- Scikit-learn: 1.5.2
- Virtual environment: `~/mlenv`

## Task 1 - Load CSV into DataFrame
- Created a CSV dataset containing 20 employee records.
- Loaded the CSV using `pd.read_csv()`.
- Verified the DataFrame shape: `(20, 4)`.

Evidence: `Task-01-Load-CSV/evidence/`

## Task 2 - Data Analysis
- Displayed the first five rows using `df.head()`.
- Generated numerical statistics using `df.describe()`.
- Confirmed 17 non-missing values in age and salary columns.

Evidence: `Task-02-Data-Analysis/evidence/`

## Task 3 - Data Cleaning
- Identified missing values using `df.isnull().sum()`.
- Removed incomplete rows using `df.dropna()`.
- Verified the cleaned DataFrame shape: `(14, 4)`.
- Confirmed zero missing values in all columns.

Evidence: `Task-03-Data-Cleaning/evidence/`

## Execution
Run the lab using:

```bash
python3 pandas_lab.py
```

## Expected Results
- Original DataFrame: `(20, 4)`
- Missing age values: `3`
- Missing salary values: `3`
- Cleaned DataFrame: `(14, 4)`
- Missing values after cleaning: `0` in every column.
