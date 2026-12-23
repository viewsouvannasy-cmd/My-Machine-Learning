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


def compute_cost(X, y, w, b):
    m = X.shape[0]

    cost = 0.0

    for i in range(m):
        err = ((np.dot(w, X[i]) + b) - y[i]) ** 2
        cost += err

    return cost / (2 * m)


def compute_gradient(X_norm, y, w, b):
    m, n = X_norm.shape

    # derviative term
    dj_dw = np.zeros(n)
    dj_db = 0.0

    for i in range(m):
        err = (np.dot(w, X_norm[i]) + b) - y[i]
        for j in range(n):
            dj_dw[j] += err * X_norm[i, j]
        dj_db += err

    dj_dw /= m
    dj_db /= m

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

    iterations = 10
    alpha = 0.01

    # rescaling feature
    X_norm, _, _ = zscore_normalization(X_train)
    _, _, j_hist = gradient_descent(X_norm, y_train, alpha, iterations)
    print(j_hist)

    check_gradient_descent(j_hist, iterations)

    plt.show()


main()
