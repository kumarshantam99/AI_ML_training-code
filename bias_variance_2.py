# Bias–Variance Tradeoff Demo
# ------------------------------------------------------------
# What this shows:
# 1) Fitting polynomials of increasing degree (model complexity)
# 2) Monte Carlo estimate of bias^2, variance, noise, and test MSE
# 3) Plots that make the tradeoff visually clear
#
# Run in a notebook cell or as a script. Requires numpy, matplotlib, scikit-learn.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# -----------------------
# Configuration
# -----------------------
rng = np.random.default_rng(42)            # Reproducible randomness
n_train = 30                                # points per training set
n_test = 400                                # dense test grid for evaluation
noise_sigma = 0.25                          # noise level (irreducible error)
degrees = list(range(0, 13))                # model complexities to try (0 = constant model)
n_mc = 120                                  # Monte Carlo repetitions for bias-variance estimates

# True data-generating function (smooth but nonlinear)
def f_true(x):
    # Feel free to change this to another smooth function
    return np.sin(2 * np.pi * x) + 0.5 * x

# Data sampler
def sample_dataset(n, rng):
    X = rng.uniform(-1.0, 1.0, size=n)
    y = f_true(X) + rng.normal(0.0, noise_sigma, size=n)
    return X.reshape(-1, 1), y

# Build a polynomial regression pipeline of given degree
def make_model(degree):
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("lin", LinearRegression())
    ])

# -----------------------
# 1) Visualize fits at a few complexities on one dataset
# -----------------------
X_train, y_train = sample_dataset(n_train, rng)
x_plot = np.linspace(-1, 1, 400).reshape(-1, 1)
y_true_plot = f_true(x_plot.ravel())

show_degrees = [0, 1, 3, 9]  # pick a few to illustrate under/overfitting
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, s=25, alpha=0.8, label="Train samples")
plt.plot(x_plot, y_true_plot, linewidth=2, label="True function")

for d in show_degrees:
    model = make_model(d)
    model.fit(X_train, y_train)
    y_hat = model.predict(x_plot)
    plt.plot(x_plot, y_hat, linewidth=1.5, label=f"Degree {d}")

plt.title("Model fits at different complexities")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------
# 2) Bias–Variance decomposition via Monte Carlo
# E_out(x) = (Bias(x))^2 + Var(x) + sigma^2
# We'll approximate each term on a dense test grid, then average over x.
# -----------------------
# Fixed test inputs for evaluation
X_test = np.linspace(-1, 1, n_test).reshape(-1, 1)
y_true_test = f_true(X_test.ravel())

# For each degree, store predictions across MC runs at all X_test points
results = {
    "degree": [],
    "test_mse": [],
    "bias2": [],
    "variance": [],
    "noise": [],
}

for d in degrees:
    preds_mc = np.zeros((n_mc, n_test))
    test_mse_runs = np.zeros(n_mc)

    for i in range(n_mc):
        Xtr, ytr = sample_dataset(n_train, rng)
        model = make_model(d)
        model.fit(Xtr, ytr)
        y_pred_test = model.predict(X_test)
        preds_mc[i] = y_pred_test
        # Test MSE against the *noiseless* f_true (standard for bias-variance visualization)
        test_mse_runs[i] = mean_squared_error(y_true_test, y_pred_test)

    # Mean prediction at each x (over datasets) -> for bias
    mean_pred = preds_mc.mean(axis=0)
    # Bias^2 at each x: (E[f_hat(x)] - f(x))^2
    bias2_x = (mean_pred - y_true_test) ** 2
    # Variance at each x: Var[f_hat(x)] over datasets
    var_x = preds_mc.var(axis=0, ddof=1)

    # Average across test x grid to get scalars
    bias2 = bias2_x.mean()
    var = var_x.mean()
    noise = noise_sigma**2  # irreducible noise (assumed known here)

    results["degree"].append(d)
    results["test_mse"].append(test_mse_runs.mean())
    results["bias2"].append(bias2)
    results["variance"].append(var)
    results["noise"].append(noise)

# Convert to arrays
deg_arr = np.array(results["degree"])
test_mse_arr = np.array(results["test_mse"])
bias2_arr = np.array(results["bias2"])
var_arr = np.array(results["variance"])
noise_arr = np.array(results["noise"])

# -----------------------
# 3) Plot the tradeoff curves
# -----------------------
plt.figure(figsize=(8, 5))
plt.plot(deg_arr, test_mse_arr, marker="o", linewidth=2, label="Test MSE (expected)")
plt.plot(deg_arr, bias2_arr, marker="o", label="Bias$^2$")
plt.plot(deg_arr, var_arr, marker="o", label="Variance")
plt.plot(deg_arr, noise_arr, marker="o", label="Noise (σ²)")
plt.title("Bias–Variance Tradeoff vs. Model Complexity")
plt.xlabel("Polynomial degree (model complexity)")
plt.ylabel("Error")
plt.xticks(degrees)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------
# 4) (Optional) Quick summary printout
# -----------------------
print("Degree |  Test MSE  |  Bias^2  |  Variance  |  Noise")
for d, e, b2, v, n0 in zip(deg_arr, test_mse_arr, bias2_arr, var_arr, noise_arr):
    print(f"{d:>6} | {e:10.4f} | {b2:8.4f} | {v:9.4f} | {n0:.4f}")

# Tips:
# - At low degrees (e.g., 0/1), Bias^2 is high (underfitting), Variance is low.
# - At high degrees, Bias^2 drops but Variance grows (overfitting).
# - Noise (σ^2) is flat: you can't beat it without changing data/measurement process.
# - Total expected test error is minimized at an intermediate complexity.
