import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

# Task 1: Line plot
x = [1, 2, 3, 4, 5]
y = [2, 3, 5, 7, 11]

plt.figure()
plt.plot(x, y, label='Line Plot')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Simple Line Plot')
plt.legend()
plt.savefig('line.png')
plt.close()

# Task 2: Bar chart
categories = ['A', 'B', 'C', 'D']
values = [4, 7, 1, 8]

plt.figure()
plt.bar(categories, values, color='lightblue')
plt.xlabel('Categories')
plt.ylabel('Values')
plt.title('Bar Chart Example')
plt.savefig('bar.png')
plt.close()

# Task 3: Histogram
rng = np.random.default_rng(42)
data = rng.standard_normal(1000)

plt.figure()
plt.hist(data, bins=30, color='green', alpha=0.7)
plt.xlabel('Data')
plt.ylabel('Frequency')
plt.title('Histogram Example')
plt.savefig('hist.png')
plt.close()

print("All three visualizations generated successfully.")
