import numpy as np


def zscore_normalization(X):
    # find the mean of feature
    mu = np.mean(X, axis=0)

    # find the standard deviation of each feature
    sigma = np.std(X, axis=0)

    # X normalized
    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma


def map_features(X_norm):
    n = X_norm.shape[1]
    cols = [X_norm[:, i] for i in range(n)]
    for i in range(n):
        for j in range(i, n):
            cols.append(X_norm[:, i] * X_norm[:, j])
    return np.column_stack(cols)


def prepare_train(X):
    X_norm, mu1, sigma1 = zscore_normalization(X)
    Phi, mu2, sigma2 = zscore_normalization(map_features(X_norm))
    return Phi, (mu1, sigma1, mu2, sigma2)


def prepare_new(X, stats):
    mu1, sigma1, mu2, sigma2 = stats
    Z = (X - mu1) / sigma1
    return (map_features(Z) - mu2) / sigma2


def compute_cost_phi(X_norm, y, w, b, lambda_=0.0):
    m = X_norm.shape[0]
    err = X_norm @ w + b - y
    return (err @ err) / (2 * m) + lambda_ * (w @ w) / (2 * m)


def compute_gradient_phi(X_norm, y, w, b, lambda_=0.0):
    m = X_norm.shape[0]
    err = X_norm @ w + b - y

    # derviative term
    dj_dw = X_norm.T @ err / m + (lambda_ / m) * w
    dj_db = np.mean(err)

    return dj_dw, dj_db


def gradient_descent_phi(X_norm, y, alpha=0.01, num_iters=100, lambda_=0.0):
    n = X_norm.shape[1]

    w = np.zeros(n)
    b = 0.0
    j_history = []

    for _ in range(num_iters):
        dj_dw, dj_db = compute_gradient_phi(X_norm, y, w, b, lambda_)
        j_history.append(compute_cost_phi(X_norm, y, w, b, lambda_))
        w -= alpha * dj_dw
        b -= alpha * dj_db

    return w, b, j_history


def predict_phi(x_input, stats, w, b):
    x = np.array(x_input).reshape(1, -1)
    return (prepare_new(x, stats) @ w + b)[0]
