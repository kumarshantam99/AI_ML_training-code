import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Generate synthetic data (y = 3x + 2 + noise)
# -----------------------------
np.random.seed(42)
X = 2 * np.random.rand(100, 1)   # 100 samples, single feature
y = 3 * X + 2 + np.random.randn(100, 1)

# -----------------------------
# Step 2: Initialize parameters as scalars
# -----------------------------
m = np.random.randn()  # slope
b = np.random.randn()  # intercept

# Learning rate
alpha = 0.1
epochs = 20

# Store history
m_hist, b_hist, loss_hist = [], [], []

# -----------------------------
# Step 3: Implement Stochastic Gradient Descent
# -----------------------------
for epoch in range(epochs):
    total_loss = 0
    for i in range(len(X)):
        # Random sample
        idx = np.random.randint(0, len(X))
        xi = X[idx][0]
        yi = y[idx][0]

        # Prediction
        y_pred = m * xi + b

        # Gradients
        dm = -2 * xi * (yi - y_pred)
        db = -2 * (yi - y_pred)

        # Update parameters
        m -= alpha * dm
        b -= alpha * db

        # Track loss for this sample
        total_loss += (yi - y_pred) ** 2

    # Average loss this epoch
    avg_loss = total_loss / len(X)
    m_hist.append(m)
    b_hist.append(b)
    loss_hist.append(avg_loss)

    print(f"Epoch {epoch+1}: m = {m:.3f}, b = {b:.3f}, Loss = {avg_loss:.3f}")

# -----------------------------
# Step 4: Plot regression line
# -----------------------------
plt.scatter(X, y, color="blue", alpha=0.6, label="Data")
plt.plot(X, m * X + b, color="red", linewidth=2, label="SGD Fit")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression using SGD")
plt.legend()
plt.show()

# -----------------------------
# Step 5: Plot Loss Decrease
# -----------------------------
plt.plot(range(1, epochs+1), loss_hist, marker="o", color="purple")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Loss Decreasing Over Epochs with SGD")
plt.grid(True)
plt.show()
