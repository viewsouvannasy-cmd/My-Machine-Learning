import matplotlib.pyplot as plt
import numpy as np

from training_data import X_train, y_train, feature_names
from graph import check_gradient_descent, try_learning_rate, feature_target_scatter
from compute import gradient_descent, predict, prepare_train


def main():

    iterations = 100
    alpha = 0.1
    # lambda_ = 0.0

    Phi_train, states = prepare_train(X_train)

    # w, b, j_hist = gradient_descent(Phi, y_train, alpha, iterations, lambda_)

    for lambda_ in [0, 0.1, 1, 3, 10, 30]:
        w, b, hist = gradient_descent(
            Phi_train, y_train, alpha, iterations, lambda_=lambda_
        )
        prediction = predict(
            [8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23],
            states,
            w,
            b,
        )
        print(prediction)

    # feature_target_scatter(
    #     Phi[0:100], X_train[0:100], y_train[0:100], w, b, feature_names
    # )

    # try_learning_rate(
    #     Phi,
    #     y_train,
    #     [0.001, 0.003, 0.01, 0.03],
    #     iterations,
    # )

    # check_gradient_descent(j_hist, iterations)

    plt.show()


main()


# [8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23]
# actual y = 4.526
