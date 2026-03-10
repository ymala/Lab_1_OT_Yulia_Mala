import time
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


########### AI_GENERATED CODE ##########
def plot_single_convergence(gamma: float, history: list):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(history)), history, color='tab:blue', linewidth=1.5)
    # if gamma > 0.002:
    #     ax.set_yscale('log')
    ax.set_yscale('log')
    # Примусова установка цілих чисел для осі ітерацій
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Function Value")
    ax.set_title(f"Gradient Descent Convergence (Gamma = {gamma})")
    ax.grid(True, which="both", ls="-", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"rosen_vals_gamma_{gamma}.png")
########### END OF AI_GENERATED CODE ##########


def calculate_objective(x1: float, x2: float) -> float:
    return 100 * (x2 - x1 ** 2) ** 2 + (1 - x1) ** 2


def compute_gradient(x1: float, x2: float) -> (float, float):
    return (-400 * x1 * (x2 - x1 ** 2) - 2 * (1 - x1),
            200 * (x2 - x1 ** 2))


def get_l2_norm(x1: float, x2: float) -> float:
    return (x1 ** 2 + x2 ** 2) ** 0.5


def gradient_descent(x1: float, x2: float, gamma: float):
    counter = 0
    func_values = [calculate_objective(x1, x2)]
    grad_x1, grad_x2 = compute_gradient(x1, x2)
    grad_norm = get_l2_norm(grad_x1, grad_x2)

    while counter < 10000 and grad_norm > 1e-4:

        try:
            grad_x1, grad_x2 = compute_gradient(x1, x2)
            x1, x2 = x1 - gamma * grad_x1, x2 - gamma * grad_x2
            f_value = calculate_objective(x1, x2)
            func_values.append(f_value)
            counter += 1
            grad_norm = get_l2_norm(grad_x1, grad_x2)

        except OverflowError:
            print(f"Divergence detected at iteration {counter}")
            break

    return x1, x2, counter, func_values, grad_norm


if __name__ == '__main__':

    f_values_diff_gamma = dict()

    for gamma in [0.1, 0.01, 0.001]:
        start = time.perf_counter()
        x1, x2, counter, f_values, gradient_norm = gradient_descent(-2, 2, gamma)
        f_values_diff_gamma[gamma] = f_values

        print(f"Gamma is {gamma}")
        print(f"x1 = {x1:.2e}, x2 = {x2:.2e}")
        print(f"It took {counter} iterations")
        print(f"Gradient norm was {gradient_norm:.2e}")

        elapsed = time.perf_counter() - start
        print(f"Time elapsed: {elapsed:.4f} sec\n")

        plot_single_convergence(gamma, f_values)
