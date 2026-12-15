Lab 37: Simple Dimensionality Reduction (PCA)

Objectives:
- Understand Principal Component Analysis (PCA).
- Standardize dataset features.
- Reduce dimensions using PCA.
- Calculate explained variance.
- Train and evaluate Logistic Regression.

Task 1: Dataset Preparation
- Dataset: Iris (scikit-learn)
- Total samples: 150
- Original features: 4
- Classes: 3

Task 2: Data Preprocessing
Used StandardScaler to standardize all features.
- Mean after scaling: approximately 0
- Standard deviation: 1

Task 3: Applying PCA
Applied PCA to standardized features.
- Original shape: (150, 4)
- Transformed shape: (150, 4)

Task 4: Explained Variance
- PC1: 72.96%
- PC2: 22.85%
- PC3: 3.67%
- PC4: 0.52%
- Cumulative variance with 2 components: 95.81%
- Components required for 95% variance: 2

Scree plot saved as scree.png.

Task 5: Classification
Classifier: Logistic Regression
Train/test split: 70/30
Random state: 42

Results:
- Accuracy with 2 PCA components: 91.11%
- Accuracy with all 4 features: 100%

Conclusion:
PCA reduced the dataset from four features to two components while retaining 95.81% of the variance. Logistic Regression achieved 91.11% accuracy using the reduced dataset.

Project Files:
- pca_lab.py
- scree.png
- classification_results.csv
- evidence/pca_run.txt
- requirements.txt

Execution:
python pca_lab.py
