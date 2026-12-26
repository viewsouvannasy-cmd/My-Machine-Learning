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


def generalteGraphCompareModel(
    phi_train, states, X_norm, X_train, y_train, alpha_dist, iterations_dist, length
):
    alpha, alpha_phi = alpha_dist.values()
    iterations, iterations_phi = iterations_dist.values()

    mu1, sigma1, _, _ = states

    graph_phi = f"#With Ploynomial alpha: {alpha_phi}, iterations: {iterations_phi}\n"
    graph_normal = f"#Without Ploynomial alpha: {alpha}, iterations: {iterations}\n"
    graph_target = f"#Target\n"

    for index, lambda_ in enumerate([0, 0.1, 1, 3, 10, 30]):
        w_phi, b_phi, _ = gradient_descent_phi(
            phi_train, y_train, alpha_phi, iterations_phi, lambda_=lambda_
        )

        row = ""
        total_cost_phi = 0.0
        tatal_cost = 0.0
        for i in range(length):
            space = 8
            if index == 0:
                has_lambda_column = "lambda" if i == 0 else ""
                graph_phi += f"{has_lambda_column}{' ' * space}x{i}"

                # withoutd ploynomial
                skin_first_column = (space + 6) if i == 0 else space
                graph_normal += f"{' ' * skin_first_column}x{i}"

                # target
                graph_target += f"{' ' * skin_first_column}x{i}"

                if i == length - 1:
                    graph_phi += f"{' ' * space}total_cost\n"
                    graph_normal += f"{' ' * skin_first_column}total_cost\n"
                    graph_target += "\n"

            # withoutd ploynomial
            if index == 1:
                w, b, _ = gradient_descent(
                    X_norm,
                    y_train,
                    alpha,
                    iterations,
                )

                prediction = f"{predict(X_train[i], mu1, sigma1, w, b):.4f}"

                tatal_cost += float(prediction) - y_train[i]

                skin_first_column = (
                    (space + 6) if i == 0 else (2 + space) - (len(prediction))
                )

                graph_normal += f"{" " * skin_first_column}{prediction}"

                if i == length - 1:
                    graph_normal += f"{" " * skin_first_column}{tatal_cost:.4f}\n"

                y_train_str = f"{y_train[i]:.4f}"
                skin_first_column_target = (
                    (space + 6) if i == 0 else (2 + space) - (len(y_train_str))
                )
                graph_target += f"{" " * skin_first_column_target}{y_train_str}"

            prediction_phi = f"{predict_phi(X_train[i], states, w_phi, b_phi):.4f}"

            remain_space = 0

            if i == 0:
                remain_space = (6 - len(str(lambda_))) + space
                row += f"{lambda_}{' ' * remain_space}"
                remain_space = 0

            remain_space = (space + 2) - len(prediction_phi)
            row += f"{prediction_phi}{' ' * remain_space}"

            total_cost_phi += float(prediction_phi) - y_train[i]

            if i == length - 1:
                row += f"{total_cost_phi:.4f}"

        row += "\n"
        graph_phi += row

    print(graph_phi)
    print(graph_normal)
    print(graph_target)
