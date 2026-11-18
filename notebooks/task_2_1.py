# %% # noqa
import matplotlib.pyplot as plt
import torch

from dl_02456.oscillator.data import (
    INFERENCE_INTERVAL,
    INITIAL_TIME,
    TRAINING_INTERVAL,
    OscillatorParams,
    compute_exact_displacement,
    generate_training_data,
)
from dl_02456.oscillator.plotting import plot_reference

torch.set_default_dtype(torch.float64)

# %%
OSCILLATOR = OscillatorParams()
SEED = 666
POINT_COUNT = 10

# %%
t_data, x_data = generate_training_data(
    point_count=POINT_COUNT,
    interval=TRAINING_INTERVAL,
    params=OSCILLATOR,
    sampling_method="uniform_grid",
    seed=SEED,
)

print(f"delta = {OSCILLATOR.delta}")
print(f"omega_0 = {OSCILLATOR.omega_0}")
print(f"omega = {OSCILLATOR.omega}")
print(f"phi = {OSCILLATOR.phi}")
print(f"A = {OSCILLATOR.A}")
print(f"x(0) = {compute_exact_displacement(torch.tensor(INITIAL_TIME), OSCILLATOR).item()}")

figure, axis = plt.subplots(figsize=(8, 4))
plot_reference(
    axis,
    OSCILLATOR,
    t_data,
    x_data,
    training_interval=TRAINING_INTERVAL,
    evaluation_interval=INFERENCE_INTERVAL,
)
axis.legend()
axis.set_title("Task 2.1")
plt.show()
