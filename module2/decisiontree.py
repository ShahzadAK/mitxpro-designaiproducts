"""
Author: Shahzad Ali
Date: 2025-10-28
Version: 1.0
Description: 
    Decision tree classifier to predict whether a customer buys a product
    based on number of visits and total time spent on a webpage.
"""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Data
data = {
    'Visits': [3,4,1,1,2,4,3,5,7],
    'Time':   [3,9,2,3,5,11,8,8,15],
    'Bought': [1,1,0,1,0,0,1,0,1]
}
df = pd.DataFrame(data)

X = df[['Visits', 'Time']]
y = df['Bought']

# Create and train the model
tree = DecisionTreeClassifier(max_depth=3, random_state=0)
tree.fit(X, y)

# Visualize the tree
plt.figure(figsize=(10,6))
plot_tree(tree, feature_names=['Visits', 'Time'], class_names=['No', 'Yes'], filled=True)
plt.show()

