import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Sample dataset (2 features, 5 samples)
data = np.array([
    [10, 100],
    [20, 200],
    [30, 300],
    [40, 400],
    [50, 500]
])

# Standardization
scaler_standard = StandardScaler()
data_standardized = scaler_standard.fit_transform(data)

# Normalization (Min-Max scaling to range [0,1])
scaler_minmax = MinMaxScaler()
data_normalized = scaler_minmax.fit_transform(data)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original data
axes[0].scatter(data[:, 0], data[:, 1], color="blue")
axes[0].set_title("Original Data")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")

# Standardized data
axes[1].scatter(data_standardized[:, 0], data_standardized[:, 1], color="green")
axes[1].set_title("Standardized Data (mean=0, std=1)")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")

# Normalized data
axes[2].scatter(data_normalized[:, 0], data_normalized[:, 1], color="red")
axes[2].set_title("Normalized Data (range [0,1])")
axes[2].set_xlabel("Feature 1")
axes[2].set_ylabel("Feature 2")

plt.tight_layout()
plt.show()


"""
🔑 Why Standardization is Needed

Different scales: Features in a dataset might be measured in different units (e.g., height in centimeters vs. income in dollars). Without standardization, the feature with the larger range could disproportionately influence the model.

Improves optimization: Many algorithms (like gradient descent–based models) converge faster when features are standardized.

Better distance metrics: For algorithms like KNN, k-means, or SVMs, where distance calculations matter, standardized data ensures fair comparisons.
"""

"""
✅ When to Use Standardization

Algorithms sensitive to feature scales:

KNN, K-means clustering

PCA (Principal Component Analysis)

Logistic/Linear Regression (with gradient descent)

SVM

Neural Networks

Less critical for tree-based models (e.g., Decision Trees, Random Forest, XGBoost) since they split on thresholds, not distances.
"""