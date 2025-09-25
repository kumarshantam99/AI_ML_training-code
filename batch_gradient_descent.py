import numpy as np
import matplotlib.pyplot as plt

class BatchGradientDescent:
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.cost_history = []
        
    def cost_function(self, X, y, theta):
        """Mean Squared Error cost function"""
        m = len(y)
        predictions = X.dot(theta)
        cost = (1/(2*m)) * np.sum((predictions - y)**2)
        return cost
    
    def compute_gradients(self, X, y, theta):
        """Compute gradients for all parameters using entire dataset"""
        m = len(y)
        predictions = X.dot(theta)
        gradients = (1/m) * X.T.dot(predictions - y)
        return gradients
    
    def fit(self, X, y):
        """Train using batch gradient descent"""
        # Add bias term (intercept)
        X_with_bias = np.column_stack([np.ones(X.shape[0]), X])
        
        # Initialize parameters
        n_features = X_with_bias.shape[1]
        self.theta = np.random.normal(0, 0.01, n_features)
        
        # Training loop
        for i in range(self.max_iterations):
            # Calculate cost
            cost = self.cost_function(X_with_bias, y, self.theta)
            self.cost_history.append(cost)
            
            # Compute gradients using entire dataset
            gradients = self.compute_gradients(X_with_bias, y, self.theta)
            
            # Update parameters
            self.theta = self.theta - self.learning_rate * gradients
            
            # Check for convergence
            if i > 0 and abs(self.cost_history[-2] - self.cost_history[-1]) < self.tolerance:
                print(f"Converged after {i+1} iterations")
                break
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        X_with_bias = np.column_stack([np.ones(X.shape[0]), X])
        return X_with_bias.dot(self.theta)
    
    def plot_cost_history(self):
        """Plot cost function over iterations"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.cost_history)
        plt.title('Cost Function Over Iterations')
        plt.xlabel('Iterations')
        plt.ylabel('Cost')
        plt.grid(True)
        plt.show()

# Example usage: Linear Regression
def generate_sample_data(n_samples=100):
    """Generate sample data for demonstration"""
    np.random.seed(42)
    X = 2 * np.random.rand(n_samples, 1)
    y = 4 + 3 * X.ravel() + np.random.randn(n_samples)
    return X, y

# Generate sample data
X_train, y_train = generate_sample_data(100)

# Create and train model
model = BatchGradientDescent(learning_rate=0.1, max_iterations=1000)
model.fit(X_train, y_train)

print(f"Final parameters: {model.theta}")
print(f"Intercept: {model.theta[0]:.3f}")
print(f"Slope: {model.theta[1]:.3f}")

# Make predictions
X_test = np.array([[0], [1], [2]])
predictions = model.predict(X_test)
print(f"Predictions: {predictions}")

# Plot results
plt.figure(figsize=(12, 5))

# Plot 1: Data and fitted line
plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, alpha=0.6, label='Training Data')
X_plot = np.linspace(0, 2, 100).reshape(-1, 1)
y_plot = model.predict(X_plot)
plt.plot(X_plot, y_plot, 'r-', label='Fitted Line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression with Batch GD')
plt.legend()
plt.grid(True)

# Plot 2: Cost history
plt.subplot(1, 2, 2)
plt.plot(model.cost_history)
plt.title('Cost Function Over Iterations')
plt.xlabel('Iterations')
plt.ylabel('Cost')
plt.grid(True)

plt.tight_layout()
plt.show()

# Comparison with different learning rates
learning_rates = [0.001, 0.01, 0.1, 1.0]
plt.figure(figsize=(12, 8))

for i, lr in enumerate(learning_rates):
    model_lr = BatchGradientDescent(learning_rate=lr, max_iterations=100)
    model_lr.fit(X_train, y_train)
    
    plt.subplot(2, 2, i+1)
    plt.plot(model_lr.cost_history)
    plt.title(f'Learning Rate = {lr}')
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.grid(True)

plt.tight_layout()
plt.show()