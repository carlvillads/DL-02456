"""Testing for task 2_1."""

import matplotlib.pyplot as plt
import numpy as np


def cf_sol(reps: int = 10, m: float = 1, mu: float = 5, k: int = 500) -> list:
    """Test for closed form solution."""
    ## constants
    # m mass, float
    # mu friction, float
    # spring constant, int
    # x0 = 1  mass displacement from equilibrium point, int
    # velocity = 0  dx/dt(0), int

    # initial conditions at time t = 0
    delta = mu / (2 * m)  # int
    omega_0 = np.sqrt(k)  # int
    omega = np.sqrt(omega_0**2 - delta**2)  # int

    # closed form solution
    phi = np.arctan(-delta / omega)
    A = 1 / (2 * np.cos(phi))
    low = 0
    high = 0.5
    t_random = np.random.randint(low=low, high=high, size=tuple, dtype=int)
    print(t_random)
    t_times = np.sort(t_random, descending=False)

    x = []
    for t in t_times:
        x_point = float(np.exp(-delta * t) * (2 * A * np.cos(phi + omega * t)))
        x.append(x_point)

    return [x, t_times]


reps = 10
x_point = cf_sol(reps=reps)
plt.figure()
plt.plot(x_point[1], x_point[0])
plt.grid()
plt.title("Dampened Oscillator with timepoints between 0 and 0.5")
plt.show()
