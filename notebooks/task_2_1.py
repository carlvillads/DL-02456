# %%
import matplotlib.pyplot as plt
import torch

from dl_02456.oscillator.data import (
    OscillatorParams,
    compute_actual_displacement,
    generate_training_data,
)
from dl_02456.oscillator.plotting import plot_reference

torch.set_default_dtype(torch.float64)

# %%
OSCILLATOR = OscillatorParams()
SEED = 666
POINT_COUNT = 10

INITIAL_TIME = 0.0
INITIAL_DISPLACEMENT = 1.0
INITIAL_VELOCITY = 0.0

TRAINING_INTERVAL = (0.0, 0.5)
INFERENCE_INTERVAL = (0.0, 1.0)

# %%
training_times, training_displacements = generate_training_data(
    point_count=POINT_COUNT,
    interval=TRAINING_INTERVAL,
    sampling_method="uniform_grid",
    params=OSCILLATOR,
    seed=SEED,
)

print(f"delta = {OSCILLATOR.delta}")
print(f"omega_0 = {OSCILLATOR.omega_0}")
print(f"omega = {OSCILLATOR.omega}")
print(f"phi = {OSCILLATOR.phi}")
print(f"A = {OSCILLATOR.A}")
print("x(0) =", compute_actual_displacement(torch.tensor(INITIAL_TIME), OSCILLATOR).item())

figure, axis = plt.subplots(figsize=(8, 4))
plot_reference(
    axis,
    OSCILLATOR,
    TRAINING_INTERVAL,
    eval_point_count=POINT_COUNT,
    eval_interval=INFERENCE_INTERVAL,
    training_times=training_times,
    training_displacements=training_displacements,
)
axis.set_title("Task 2.1")
plt.show()

# %%
