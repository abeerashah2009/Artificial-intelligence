import numpy as np

# Task 1.2: Create a 1D array
arr1 = np.array([1, 2, 3, 4, 5])
print("1D Array:", arr1)

# Task 1.3: Create a 2D array
arr2 = np.array([[1, 2, 3], [4, 5, 6]])
print("2D Array:")
print(arr2)

# Task 2.1: Access an element
element = arr1[2]
print("Accessed Element:", element)

# Task 2.2: Slice rows 0-1 and columns 1-2
subarray = arr2[0:2, 1:3]
print("Sliced Array:")
print(subarray)

# Task 3.1: Reshape the 1D array
reshaped_array = arr1.reshape(5, 1)
print("Reshaped Array:")
print(reshaped_array)

# Task 3.2: Calculate mean
mean_value = np.mean(arr1)
print("Mean:", mean_value)

# Task 3.3: Calculate sum
total_sum = np.sum(arr2)
print("Total Sum:", total_sum)
