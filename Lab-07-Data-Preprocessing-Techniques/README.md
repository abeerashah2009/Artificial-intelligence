# Lab 07 - Data Preprocessing Techniques

## Objectives
- Understand the importance of data preprocessing.
- Identify and handle missing data.
- Normalize numeric data using Min-Max scaling.
- Convert categorical data using One-Hot Encoding.

## Environment
- Operating System: Ubuntu 24.04
- Python: 3.12.3
- Pandas: 2.2.3
- Scikit-learn: 1.5.2
- Virtual Environment: `~/mlenv`

## Dataset
Created `sample_data.csv` containing:
- An ID column.
- A numeric column with two missing values.
- A categorical column with one missing value.

## Task 1 - Handle Missing Data
- Loaded the dataset using Pandas.
- Identified missing values using `isnull().sum()`.
- Removed incomplete rows using `dropna()`.
- Filled missing numeric values using the column mean.
- Filled missing categorical values with `Unknown`.
- Verified that no missing values remained.

Evidence: `Task-01-Missing-Data/evidence/`

## Task 2 - Min-Max Scaling
- Selected `numeric_column`.
- Applied `MinMaxScaler` from Scikit-learn.
- Created `normalized_column`.
- Verified the normalized minimum and maximum values.

Evidence: `Task-02-MinMax-Scaling/evidence/`

## Task 3 - One-Hot Encoding
- Selected `categorical_column`.
- Applied Pandas `get_dummies()` with `dtype=int`.
- Generated separate binary columns for Berlin, London, Paris, and Unknown.
- Verified that the missing category was represented by the Unknown column.

Evidence: `Task-03-OneHot-Encoding/evidence/`

## Project Files
- `sample_data.csv` - Sample dataset.
- `prep.py` - Complete preprocessing script.
- `Task-01-Missing-Data/` - Missing data evidence.
- `Task-02-MinMax-Scaling/` - Scaling evidence.
- `Task-03-OneHot-Encoding/` - Encoding evidence.

## Run Instructions

Activate the virtual environment:

```bash
source ~/mlenv/bin/activate
```

Navigate to the lab directory:

```bash
cd ~/Artificial-intelligence/Lab-07-Data-Preprocessing-Techniques
```

Execute the complete script:

```bash
python prep.py
```

## Conclusion
Successfully completed three fundamental data preprocessing techniques: missing data handling, Min-Max normalization, and categorical One-Hot Encoding using Pandas and Scikit-learn.
