import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_single_convergence(gamma: float, history: list):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(history)), history, color='tab:blue', linewidth=1.5)
    if gamma > 0.02:
        ax.set_yscale('log')
    # ax.set_yscale('log')
    # Примусова установка цілих чисел для осі ітерацій
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Function Value")
    ax.set_title(f"Gradient Descent Convergence (Gamma = {gamma:.4f})")
    ax.grid(True, which="both", ls="-", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"least_vals_gamma_{gamma:.4f}.png")


def calculate_objective(A, x, b) -> float:
    return (np.linalg.norm(A @ x - b) ** 2) / (2 * m)


def compute_gradient(A, x, b):
    return (A.T @ (A @ x - b)) / m


def gradient_descent(A, x, b, gamma):
    counter = 0
    func_values = [calculate_objective(A, x, b, )]
    print(f"Iteration {counter}: func value is {func_values[0]:.2e}")

    while counter < 50:

        try:
            grad = compute_gradient(A, x, b)
            x = x - gamma * grad
            f_value = calculate_objective(A, x, b)
            func_values.append(f_value)
            counter += 1

        except OverflowError:
            print(f"Divergence detected at iteration {counter}")
            break

        if counter % 5 == 0:
            print(f"Iteration {counter}: func value is {f_value:.2e}")

    return x, func_values


########### AI_GENERATED CODE ##########
m, n = 100, 3  # 100 квартир, 3 характеристики
A = np.random.uniform(1, 10, (m, n))  # Значення ознак від 1 до 10
x_true = np.array([1.5, -2.0, 5.0])
noise = np.random.normal(0, 0.5, m)
b = A @ x_true + noise
########### END OF AI_GENERATED CODE ##########

x_start = np.random.uniform(-12, 12, 3)

beta = (np.linalg.norm(A, 2) ** 2) / m
lipschitz = (np.linalg.norm((A.T @ A) * 20, 2) + np.linalg.norm(A.T @ b, 2)) / m

if __name__ == '__main__':
    print(f"||x_start|| = {np.linalg.norm(x_start):.2f}")
    print(f"||x_start - x*|| = {np.linalg.norm(x_start - x_true):.2f}")

    for gamma in [0.1, 1 / beta, 1 / lipschitz]:
        start = time.perf_counter()
        print(f"\nGamma is {gamma:.4f}")
        x, func_values = gradient_descent(A, x_start, b, gamma)

        elapsed = time.perf_counter() - start
        print(f"Time elapsed: {elapsed:.4f} sec")

        plot_single_convergence(gamma, func_values)
