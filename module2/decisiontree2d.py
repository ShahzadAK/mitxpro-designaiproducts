"""
Author: Shahzad Ali
Date: 2025-10-28
Version: 1.0
Description: 
    Decision tree classifier to predict whether a customer buys a product
    based on number of visits and total time spent on a webpage.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

# -----------------------------
# Step 1: Data
# -----------------------------
data = {
    'Visits': [3,4,1,1,2,4,3,5,7],
    'Time':   [3,9,2,3,5,11,8,8,15],
    'Bought': [1,1,0,1,0,0,1,0,1]
}
df = pd.DataFrame(data)
X = df[['Visits', 'Time']]
y = df['Bought']

# -----------------------------
# Step 2: Train and visualize tree
# -----------------------------
tree = DecisionTreeClassifier(max_depth=3, random_state=0)
tree.fit(X, y)

# -----------------------------
# Step 3: Plot decision boundaries
# -----------------------------
x_min, x_max = X['Visits'].min() - 1, X['Visits'].max() + 1
y_min, y_max = X['Time'].min() - 1, X['Time'].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))
Z = tree.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X['Visits'], X['Time'], c=y, s=80, edgecolors='k', cmap='coolwarm')
plt.xlabel('Number of Visits')
plt.ylabel('Total Time (minutes)')
plt.title('Decision Tree Classification: Bought or Not')
plt.show()

