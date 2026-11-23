"""Task 2.4."""

# %%
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.verify_gradients import run_gradient_verification

config = OscillatorConfig.load("task_2_3_lbfgs_lphys_large")
seed = 666
epsilon = 1e-5
tolerance = 1e-6

# %%
# compare analytical and finite-diff. gradients for a random network
results = run_gradient_verification(config, seed, epsilon)

# %%
print(f"seed: {seed}, epsilon = {epsilon:.0e}, float64\n")
print(f"{'loss term':<18} {'param':<10} {'max elem. error':>20} {'normwise error':>20}")
print("-" * 60)
for result in results:
    print(
        f"{result['loss_term']:<18} {result['parameter']:<10} {result['max_elementwise_error']:>20} {result['normwise_error']:>20}"
    )

# %%
worst_error = max(result["max_elementwise_error"] for result in results)
print(f"The worst error is: {worst_error}")
print("Within tolerance?: ", worst_error < tolerance)

# %%
# entries of W1 for total loss
for result in results:
    if result["loss_term"] == "total" and result["parameter"] == "W1":
        w1_result = result

print("total loss, dL/dW1_j for every hidden unit j")
print(f"{'j':>3} {'analytical':>14} {'finite diff.':>14}\n", "-" * 35)
analytical = w1_result["analytical_gradient"].flatten()
numerical = w1_result["numerical_gradient"].flatten()
for j in range(len(analytical)):
    print(f"{j:>3} {analytical[j].item():>14.8f} {numerical[j].item():>14.8f}")

# %%
print("effect of epsilon\n")
for k in range(1, 13):
    epsilon = 10.0 ** (-k)
    sweeps_reults = run_gradient_verification(config, seed, epsilon)
    print(f"epsilon = 1e-{k:02d}: {sweeps_reults[0]['normwise_error']}")
