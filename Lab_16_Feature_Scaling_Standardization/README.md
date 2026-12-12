# Lab 16: Feature Scaling (Standardization)

## Objective
Understand feature scaling and apply `StandardScaler` to standardize numerical features before training a Logistic Regression model.

## Environment
- OS: Ubuntu 24.04
- Python: 3.12.3
- scikit-learn: 1.5.2
- pandas: 2.2.3
- NumPy: 2.1.2

## Tasks Completed
1. Created a Python virtual environment and installed required libraries.
2. Generated a synthetic dataset containing two numerical features with different scales.
3. Split the dataset into training and testing sets.
4. Applied `StandardScaler`, fitting it only on the training data.
5. Verified standardized training features have approximately zero mean and unit standard deviation.
6. Trained and compared Logistic Regression models with and without feature scaling.

## Results

| Metric | Without Scaling | With Scaling |
|---|---:|---:|
| Accuracy | 0.6833 | 0.9167 |

- Dataset size: 300 rows.
- Training feature means after scaling: approximately zero.
- Training feature standard deviations after scaling: 1.0.
- Accuracy improvement: 23.34 percentage points.

## Conclusion
Feature scaling significantly improved the Logistic Regression model's accuracy in this experiment. Standardization is important for scale-sensitive algorithms because features with different numerical ranges can affect model optimization.

## Project Files
- `scale_lab.py` — dataset generation, scaling, and model comparison.
- `requirements.txt` — required Python packages.
- `evidence/task_results.txt` — experiment output.
- `.gitignore` — excludes virtual environments and generated cache files.

## Run
```bash
source venv/bin/activate
pip install -r requirements.txt
python scale_lab.py
```
