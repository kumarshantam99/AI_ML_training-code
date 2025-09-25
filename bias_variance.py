import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1) Synthetic data
# ---------------------------
rng = np.random.default_rng(0)

def f(x):
    return np.sin(2*np.pi*x)

# small, noisy train; bigger validation
x_train = rng.uniform(0, 1, size=25)
y_train = f(x_train) + rng.normal(0, 0.25, size=x_train.shape)

x_val = rng.uniform(0, 1, size=200)
y_val = f(x_val) + rng.normal(0, 0.25, size=x_val.shape)

x_plot = np.linspace(0, 1, 400)

# ---------------------------
# 2) Utilities
# ---------------------------
def poly_features(x, degree):
    x = np.asarray(x).reshape(-1, 1)
    return np.hstack([x**d for d in range(0, degree+1)])

def fit_poly(x, y, degree, ridge_lambda=0.0):
    """Fit polynomial with optional Ridge (λ * sum(w^2))."""
    Phi = poly_features(x, degree)
    A = Phi.T @ Phi + ridge_lambda * np.eye(Phi.shape[1])
    w = np.linalg.pinv(A) @ (Phi.T @ y)
    return w

def predict_poly(x, w):
    degree = len(w) - 1
    Phi = poly_features(x, degree)
    return Phi @ w

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# ---------------------------
# 3) Sweep Ridge strengths for degree 9
# ---------------------------
deg = 9
lambdas = [0.0, 0.01, 0.1, 1.0, 10.0]  # try a range; feel free to tweak

results = []
for lam in lambdas:
    w = fit_poly(x_train, y_train, deg, ridge_lambda=lam)
    yhat_train = predict_poly(x_train, w)
    yhat_val   = predict_poly(x_val,   w)
    results.append({
        "lambda": lam,
        "w": w,
        "train_mse": mse(y_train, yhat_train),
        "val_mse":   mse(y_val,   yhat_val),
        "y_plot":    predict_poly(x_plot, w).ravel()
    })

# ---------------------------
# 4) Plot: all curves overlaid (see smoothing as λ grows)
# ---------------------------
plt.figure(figsize=(9,5))
plt.scatter(x_train, y_train, alpha=0.7, label="Train data")
plt.plot(x_plot, f(x_plot), linewidth=2, label="True function")

for r in results:
    plt.plot(x_plot, r["y_plot"], linewidth=1.5, label=f"λ={r['lambda']}")
plt.title("Degree 9 Polynomial — Effect of Ridge Regularization")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(ncol=2)
plt.show()

# ---------------------------
# 5) Plot: Train/Val MSE vs λ (log-scale x)
# ---------------------------
plt.figure(figsize=(7,4))
lam_x = np.array(lambdas) + 1e-12  # avoid log(0) if λ=0 included
train = [r["train_mse"] for r in results]
val   = [r["val_mse"]   for r in results]

plt.plot(lam_x, train, marker="o", label="Train MSE")
plt.plot(lam_x, val,   marker="s", label="Validation MSE")
plt.xscale("log")
plt.xlabel("Ridge λ (log scale)")
plt.ylabel("MSE")
plt.title("Train vs Validation Error vs Regularization Strength")
plt.legend()
plt.grid(True, which="both", ls=":")
plt.show()

# ---------------------------
# 6) Print a tidy table
# ---------------------------
print("Degree 9 with Ridge (λ sweep)")
print("{:>8} | {:>10} | {:>10}".format("lambda", "Train MSE", "Val MSE"))
print("-"*34)
for r in results:
    print("{:>8} | {:>10.4f} | {:>10.4f}".format(r["lambda"], r["train_mse"], r["val_mse"]))


"""
Overlay plot:

λ = 0 → most wiggly (overfits; low train MSE, often higher validation MSE).

As λ increases, the curve smooths (coefficients shrink), reducing variance.

If λ too large, it underfits (both errors go up).

MSE vs λ:

You’ll typically see train MSE increase with λ (less freedom to fit training noise).

Validation MSE will decrease at first (variance reduced), then increase if λ is too strong (bias dominates).

The best λ is the one with lowest validation MSE.
"""