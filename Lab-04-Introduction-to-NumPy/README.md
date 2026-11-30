# Lab 04 - Introduction to NumPy

## Objectives
Learn NumPy arrays, indexing, slicing, reshaping, and built-in numerical functions.

## Environment
- Operating System: Ubuntu 24.04
- Python: 3.12.3
- NumPy: 2.1.3
- Virtual Environment: `~/mlenv`

## Task 1 - Create Arrays
- Imported NumPy using the `np` alias.
- Created a one-dimensional array.
- Created a two-dimensional array.
- Displayed both arrays.

Evidence: `Task-01-Create-Arrays/evidence/`

## Task 2 - Indexing and Slicing
- Accessed the third element of the 1D array using `arr1[2]`.
- Selected rows 0–1 and columns 1–2 from the 2D array using slicing.

Evidence: `Task-02-Indexing-and-Slicing/evidence/`

## Task 3 - NumPy Functions
- Reshaped the 1D array into 5 rows and 1 column.
- Calculated the mean using `np.mean()`.
- Calculated the sum using `np.sum()`.

Evidence: `Task-03-NumPy-Functions/evidence/`

## Verification
Run the script:

```bash
python np_intro.py
```

Expected results:
- Accessed Element: `3`
- Mean: `3.0`
- Total Sum: `21`

Python syntax was checked successfully using `py_compile`.
