import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Generate synthetic data (y = 3x + 2 + noise)
# -----------------------------
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 3 * X + 2 + np.random.randn(100, 1)

# -----------------------------
# Step 2: Helper functions
# -----------------------------
def compute_loss(X, y, m, b):
    y_pred = m * X + b
    return np.mean((y - y_pred) ** 2)

def batch_gradient_descent(X, y, lr=0.1, epochs=20):
    m, b = np.random.randn(), np.random.randn()
    loss_hist = []
    n = len(X)
    
    for epoch in range(epochs):
        y_pred = m * X + b
        dm = (-2/n) * np.sum(X * (y - y_pred))
        db = (-2/n) * np.sum(y - y_pred)
        
        m -= lr * dm
        b -= lr * db
        
        loss_hist.append(compute_loss(X, y, m, b))
    return m, b, loss_hist

def stochastic_gradient_descent(X, y, lr=0.01, epochs=20):
    m, b = np.random.randn(), np.random.randn()
    loss_hist = []
    n = len(X)
    
    for epoch in range(epochs):
        total_loss = 0
        for i in range(n):
            idx = np.random.randint(0, n)
            xi, yi = X[idx][0], y[idx][0]
            
            y_pred = m * xi + b
            dm = -2 * xi * (yi - y_pred)
            db = -2 * (yi - y_pred)
            
            m -= lr * dm
            b -= lr * db
            
            total_loss += (yi - y_pred) ** 2
        
        loss_hist.append(total_loss / n)
    return m, b, loss_hist

def mini_batch_gradient_descent(X, y, lr=0.05, epochs=20, batch_size=16):
    m, b = np.random.randn(), np.random.randn()
    loss_hist = []
    n = len(X)
    
    for epoch in range(epochs):
        indices = np.random.permutation(n)
        X_shuffled, y_shuffled = X[indices], y[indices]
        
        for i in range(0, n, batch_size):
            Xi = X_shuffled[i:i+batch_size]
            yi = y_shuffled[i:i+batch_size]
            
            y_pred = m * Xi + b
            dm = (-2/len(Xi)) * np.sum(Xi * (yi - y_pred))
            db = (-2/len(Xi)) * np.sum(yi - y_pred)
            
            m -= lr * dm
            b -= lr * db
        
        loss_hist.append(compute_loss(X, y, m, b))
    return m, b, loss_hist

# -----------------------------
# Step 3: Run all 3 methods
# -----------------------------
m_bgd, b_bgd, loss_bgd = batch_gradient_descent(X, y)
m_sgd, b_sgd, loss_sgd = stochastic_gradient_descent(X, y)
m_mbgd, b_mbgd, loss_mbgd = mini_batch_gradient_descent(X, y)

# -----------------------------
# Step 4: Plot loss comparison
# -----------------------------
plt.figure(figsize=(12,5))

plt.plot(loss_bgd, label="Batch GD", marker="o")
plt.plot(loss_sgd, label="Stochastic GD", marker="x")
plt.plot(loss_mbgd, label="Mini-Batch GD", marker="s")

plt.xlabel("Epochs")
plt.ylabel("Loss (MSE)")
plt.title("Comparison of Batch, SGD, and Mini-Batch Gradient Descent")
plt.legend()
plt.grid(True)
plt.show()
