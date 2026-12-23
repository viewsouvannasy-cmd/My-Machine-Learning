import matplotlib.pyplot as plt
import numpy as np

from training_data import X_train, y_train


from graph import check_gradient_descent


def zscore_normalization(X):
    # find the mean of feature
    mu = np.mean(X, axis=0)

    # find the standard deviation of each feature
    sigma = np.std(X, axis=0)

    # X normalized
    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma


def compute_cost(X_norm, y, w, b):
    err = X_norm @ w + b - y
    return (err @ err) / (2 * err.shape[0])


def compute_gradient(X_norm, y, w, b):
    m = X_norm.shape[0]
    err = X_norm @ w + b - y

    # derviative term
    dj_dw = X_norm.T @ err / m
    dj_db = np.mean(err)

    return dj_dw, dj_db


def gradient_descent(X_norm, y, alpha=0.00001, num_iters=100):
    n = X_norm.shape[1]

    w = np.zeros(n)
    b = 0.0
    j_history = []

    for _ in range(num_iters):
        dj_dw, dj_db = compute_gradient(X_norm, y, w, b)
        j_history.append(compute_cost(X_norm, y, w, b))
        w -= alpha * dj_dw
        b -= alpha * dj_db

    return w, b, j_history


def main():

    iterations = 1000
    alpha = 0.01

    # rescaling feature
    X_norm, _, _ = zscore_normalization(X_train)
    _, _, j_hist = gradient_descent(X_norm, y_train, alpha, iterations)

    check_gradient_descent(j_hist, iterations)

    plt.show()


main()
