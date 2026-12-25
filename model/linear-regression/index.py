import matplotlib.pyplot as plt
import numpy as np

from training_data import X_train, y_train, feature_names
from graph import check_gradient_descent, try_learning_rate, feature_target_scatter
from compute import zscore_normalization, gradient_descent, predict


def main():

    iterations = 100
    alpha = 0.1

    # rescaling feature
    X_norm, mu, sigma = zscore_normalization(X_train)
    w, b, j_hist = gradient_descent(X_norm, y_train, alpha, iterations)

    feature_target_scatter(
        X_norm[0:100], X_train[0:100], y_train[0:100], w, b, feature_names
    )

    # try_learning_rate(
    #     X_norm,
    #     y_train,
    #     [0.001, 0.003, 0.01, 0.03],
    #     iterations,
    # )

    # check_gradient_descent(j_hist, iterations)

    # prediction = predict(
    #     [8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23],
    #     mu,
    #     sigma,
    #     w,
    #     b,
    # )
    # print(prediction)
    plt.show()


main()
