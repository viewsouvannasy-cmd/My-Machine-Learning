import matplotlib.pyplot as plt
import numpy as np

from training_data import X_train, y_train, feature_names
from graph import (
    check_gradient_descent,
    try_learning_rate,
    feature_target_scatter,
    generalteGraphCompareModel,
)
from compute import gradient_descent, predict, zscore_normalization
from compute_polynomial import prepare_train, gradient_descent_phi, predict_phi


def main():

    iterations = 1000
    alpha = 0.2

    iterations_phi = 1000
    alpha_phi = 0.1

    X_norm, mu, sigma = zscore_normalization(X_train)
    phi_train, states = prepare_train(X_train)

    w, b, _ = gradient_descent(X_norm, y_train, alpha, iterations)
    w_phi, b_phi, _ = gradient_descent_phi(
        phi_train, y_train, alpha_phi, iterations_phi, lambda_=0.0
    )

    # generalteGraphCompareModel(
    #     phi_train,
    #     states,
    #     X_norm,
    #     X_train,
    #     y_train,
    #     {"alpha": alpha, "alpha_phi": alpha_phi},
    #     {"iterations": iterations, "iterations_phi": iterations_phi},
    #     length=101,
    # )
    feature_target_scatter(
        X_norm[0:100], X_train[0:100], y_train[0:100], w, b, feature_names, color="red"
    )

    feature_target_scatter(
        phi_train[0:100], X_train[0:100], y_train[0:100], w_phi, b_phi, feature_names
    )

    # try_learning_rate(
    #     X_norm,
    #     y_train,
    #     [0.001, 0.003, 0.01, 0.03],
    #     iterations,
    # )
    # plt.figure()
    # check_gradient_descent(j_hist, iterations)

    plt.show()


main()


# [8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23]
# actual y = 4.526
