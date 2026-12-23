import matplotlib.pyplot as plt
import numpy as np


# check gradient descent is working
def check_gradient_descent(j_hist, num_items):

    plt.plot(np.arange(num_items), j_hist)
    plt.title("Check gradient descent")

    plt.xlabel("#Iterations")
    plt.ylabel("J( w(vector), b )")
