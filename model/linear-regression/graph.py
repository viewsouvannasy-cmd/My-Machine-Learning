import matplotlib.pyplot as plt
import numpy as np

from compute import gradient_descent, predict
from compute_polynomial import gradient_descent_phi, predict_phi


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


def feature_target_scatter(
    X_norm, X_train, y_train, w, b, feature_list, color="orange"
):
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
            ax.scatter(X_train[:, i], y_hats, color={color}, label="predict")
            ax.legend()
        else:
            ax.axis("off")  # hide unused boxes

    for ax in axes[:, 0]:
        ax.set_ylabel("Price (1000$)")  # label the left side of each row

    plt.tight_layout()


def generalteGraphCompareModel(
    phi_train, states, X_norm, X_train, y_train, alpha_dist, iterations_dist, length
):
    alpha, alpha_phi = alpha_dist.values()
    iterations, iterations_phi = iterations_dist.values()
    mu1, sigma1, _, _ = states
    y = np.asarray(y_train[:length], dtype=float)

    def cost(pred):
        return np.mean((np.asarray(pred) - y) ** 2) / 2

    def header(label, prefix, with_cost=True):
        text = f"{label:<8}" + "".join(f"{prefix + str(i):>11}" for i in range(length))
        return text + (f"{'cost':>13}" if with_cost else "") + "\n"

    def row(label, values, with_cost=True):
        text = f"{label:<8}" + "".join(f"{v:>11.4f}" for v in values)
        return text + (f"{cost(values):>13.4f}" if with_cost else "") + "\n"

    # Polynomial
    graph_phi = f"#With Polynomial alpha: {alpha_phi}, iterations: {iterations_phi}\n"
    graph_phi += header("lambda", "x")
    for lambda_ in [0, 0.1, 1, 3, 10, 30]:
        w_phi, b_phi, _ = gradient_descent_phi(
            phi_train, y_train, alpha_phi, iterations_phi, lambda_=lambda_
        )
        pred_phi = [
            predict_phi(X_train[i], states, w_phi, b_phi) for i in range(length)
        ]
        graph_phi += row(str(lambda_), pred_phi)

    # Without polynomial (เทรนครั้งเดียว)
    w, b, _ = gradient_descent(X_norm, y_train, alpha, iterations)
    pred = [predict(X_train[i], mu1, sigma1, w, b) for i in range(length)]

    graph_normal = f"#Without Polynomial alpha: {alpha}, iterations: {iterations}\n"
    graph_normal += header("", "x") + row("", pred)

    # Target
    graph_target = "#Target\n" + header("", "y", False) + row("", y, False)

    print(graph_phi)
    print(graph_normal)
    print(graph_target)
