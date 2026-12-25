import matplotlib.pyplot as plt
import numpy as np

from compute import gradient_descent


# check gradient descent is working
def check_gradient_descent(j_hist, num_items):

    plt.plot(np.arange(num_items), j_hist)
    plt.title("Check gradient descent")

    plt.xlabel("#Iterations")
    plt.ylabel("J( w(vector), b )")


def try_learning_rate(X_norm, y_train, alpha_list, num_iters):

    for alpha in alpha_list:
        _, _, j_hist = gradient_descent(X_norm, y_train, alpha, num_iters)

        (line,) = plt.plot(np.arange(0, num_iters), j_hist)

        plt.text(
            num_iters - 1,
            j_hist[-1],
            f" alpha = {alpha}",
            color=line.get_color(),
            va="center",
        )

    plt.xlim(right=num_iters * 1.2)
    plt.title("Try learning rate")
    plt.xlabel("#iteration")
    plt.ylabel("j(w(vector),b)")
