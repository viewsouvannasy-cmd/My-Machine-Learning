import matplotlib.pyplot as plt
import numpy as np

from compute import gradient_descent


# check gradient descent is working
def check_gradient_descent(j_hist, num_items):

    plt.plot(np.arange(num_items), j_hist, label="learning curve")
    plt.title("Check gradient descent")

    plt.xlabel("#Iterations")
    plt.ylabel("J( w(vector), b )")
    plt.legend()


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


def feature_target_scatter(X_norm, X_train, y_train, w, b, feature_list):
    m, n = X_train.shape
    ncols = 4
    nrows = (n + ncols - 1) // ncols  # 2 rows when n is 5 to 8

    y_hats = np.zeros(m)
    for i in range(m):
        y_hats[i] = np.dot(X_norm[i], w) + b

    _, axes = plt.subplots(
        nrows, ncols, figsize=(4 * ncols, 4 * nrows), sharey=True, squeeze=False
    )

    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.scatter(X_train[:, i], y_train, label="target")
            ax.set_xlabel(feature_list[i])
            ax.scatter(X_train[:, i], y_hats, color="orange", label="predict")
            ax.legend()
        else:
            ax.axis("off")  # hide unused boxes

    for ax in axes[:, 0]:
        ax.set_ylabel("Price (1000$)")  # label the left side of each row

    plt.tight_layout()
    plt.show()
