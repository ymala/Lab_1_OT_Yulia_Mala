import numpy as np
import matplotlib.pyplot as plt
import time
from matplotlib.ticker import MaxNLocator


########### AI_GENERATED CODE ##########
x = np.linspace(0, 2, 500)
y_line = x
y_ln1 = np.log(1 + x)
y_ln2 = np.log(2 + x)
plt.figure(figsize=(8, 8))
plt.plot(x, y_line, label='$y = x$', color='black', linestyle='--')
plt.plot(x, y_ln1, label='$y = \ln(1 + x)$', color='blue')
plt.plot(x, y_ln2, label='$y = \ln(2 + x)$', color='green')
plt.scatter(0, 0, color='red', zorder=5) # Нерухома точка для ln(1+x)
plt.scatter(1.146, 1.146, color='red', zorder=5) # Нерухома точка для ln(2+x)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Fixed Points for $ln(1+x)$ and $ln(2+x)$')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 2)
plt.ylim(0, 2)
plt.savefig(f"fixed_points_plot.png")

def g1(x): return 0.5 * (x - np.log(1 + x))**2
def g2(x): return 0.5 * (x - np.log(2 + x))**2

x = np.linspace(0, 2, 500)

plt.figure(figsize=(8, 5))
plt.plot(x, g1(x), label='$g_1(x) = \\frac{1}{2}(x - \\ln(1+x))^2$', color='blue')
plt.plot(x, g2(x), label='$g_2(x) = \\frac{1}{2}(x - \\ln(2+x))^2$', color='green')

plt.xlabel('x')
plt.ylabel('Objective Value')
plt.title('Objective Functions $g_1$ and $g_2$ [cite: 52]')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("objective_functions_g1_g2.png")


def plot_single_convergence(gamma: float, history: list, a: int):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(history)), history, color='tab:blue', linewidth=1.5)
    # Примусова установка цілих чисел для осі ітерацій
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Function Value")
    ax.set_title(f"Gradient Descent Convergence (Gamma = {gamma:.4f})")
    ax.grid(True, which="both", ls="-", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"fixed_points_g{a}_{gamma:.2f}.png")
########### END OF AI_GENERATED CODE ##########


# g = 0.5 * (x + np.log(a + x))**2

def calculate_objective(x: float, a: float) -> float:
    return 0.5 * (x - np.log(a + x))**2


def compute_gradient(x: float, a: float) -> float:
    return (x - np.log(a + x)) * (1 - 1 / (a + x))


def gradient_descent(x, a, gamma):
    counter = 0
    func_values = [calculate_objective(x, a)]
    print(f"Iteration {counter}: func value is {func_values[0]:.2e}")

    while counter < 100:

        try:
            grad = compute_gradient(x, a)
            x = x - gamma * grad
            f_value = calculate_objective(x, a)
            func_values.append(f_value)
            counter += 1

        except OverflowError:
            print(f"Divergence detected at iteration {counter}")
            break

        if counter % 10 == 0:
            print(f"Iteration {counter}: func value is {f_value:.2e}")

    return x, func_values


x_start = np.random.uniform(0, 2)

a1 = 1
gamma1 = 1 / 0.55

a2 = 2
gamma2 = 1 / 0.6

start = time.perf_counter()
print(f"g1 : Lipschitz = 0.55")
x1, func_values1 = gradient_descent(x_start, a1, gamma1)

elapsed = time.perf_counter() - start
print(f"Time elapsed: {elapsed:.4f} sec\n")

plot_single_convergence(gamma1, func_values1, a1)

start = time.perf_counter()
print(f"g2 : Lipschitz = 0.60")
x2, func_values2 = gradient_descent(x_start, a2, gamma2)

elapsed = time.perf_counter() - start
print(f"Time elapsed: {elapsed:.4f} sec")

plot_single_convergence(gamma2, func_values2, a2)