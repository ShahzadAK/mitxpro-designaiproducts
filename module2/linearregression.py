"""
Author: Shahzad Ali
Date: 2025-10-28
Version: 1.0
Description: 
    Linear regression classifier to predict whether a customer buys a product
    based on number of visits and total time spent on a webpage.
"""

# Email: shahzad@appthings.com.au
# License: MIT
# Python version: 3.11

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

# --- Step 1: Data ---
data = {
    'Visits': [3,4,1,1,2,4,3,5,7],
    'Time':   [3,9,2,3,5,11,8,8,15],
    'Bought': [1,1,0,1,0,0,1,0,1]
}
df = pd.DataFrame(data)

# --- Step 2: Fit model ---
X = df[['Visits', 'Time']]
y = df['Bought']
model = LinearRegression().fit(X, y)

# --- Step 3: Create a prediction surface ---
visits_range = np.linspace(df['Visits'].min(), df['Visits'].max(), 30)
time_range   = np.linspace(df['Time'].min(), df['Time'].max(), 30)
V, T = np.meshgrid(visits_range, time_range)
Z = model.predict(np.c_[V.ravel(), T.ravel()]).reshape(V.shape)

# --- Step 4: 3D Plot ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Scatter actual data points
ax.scatter(df['Visits'], df['Time'], df['Bought'], color='red', s=50, label='Actual Data')

# Plot regression plane
ax.plot_surface(V, T, Z, alpha=0.4, cmap='viridis')

ax.set_xlabel('Number of Visits')
ax.set_ylabel('Total Time (minutes)')
ax.set_zlabel('Bought (0/1)')
ax.set_title('Linear Regression: Predicting Purchase')
ax.legend()
plt.show()

