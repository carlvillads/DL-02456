import torch

from dl_02456.kinetics.data import KineticTensors
from dl_02456.models import KineticsPINN


def compute_ode_residuals(model: KineticsPINN, tensors: KineticTensors):
    scaled_time = tensors.collocation_time.clone().requires_grad_(True)
    concentrations = model.network(scaled_time)
    free = concentrations[:, 0:1]
    bound = concentrations[:, 1:2]
    # plasma = concentrations[:, 2:3]

    free_rate = torch.autograd.grad(free.sum(), scaled_time, create_graph=True)[0]
    bound_rate = torch.autograd.grad(bound.sum(), scaled_time, create_graph=True)[0]
    # plasma_rate = torch.autograd.grad(plasma.sum(), scaled_time, create_graph=True)[0]

    K1, k2, k3 = model.kinetics.rate_constants()
    time_scale = tensors.time_scale  # min
    residual_free = free_rate - time_scale * (K1 * tensors.plasma_at_collocation - (k2 + k3) * free)
    residual_bound = bound_rate - time_scale * k3 * free
    # residual_plasma = plasma_rate - time_scale * (k2 * tensors.free_at_collocation) - K1 * plasma)

    return residual_free, residual_bound
    # return residual_free, residual_bound, residual_plasma


# do we even need this? From what I got after our conversation with the TA, we want to use this for the physics loss and predict the compartments, not the signal
def pred_measured_activity(model: KineticsPINN, tensors: KineticTensors) -> torch.Tensor:
    concentrations = model.network(tensors.frame_time)
    blood_vol = model.kinetics.blood_vol_frac()
    tissue = concentrations.sum(dim=1, keepdim=True)  # C_F + C_B

    return blood_vol * tensors.whole_blood_at_frame + (1 - blood_vol) * tissue


def compute_total_loss(model: KineticsPINN, tensors: KineticTensors, lambda_phys: float):
    data_loss = (pred_measured_activity(model, tensors) - tensors.measured_activity).pow(2).mean()
    residual_free, residual_bound = compute_ode_residuals(model, tensors)
    physics_loss = residual_free.pow(2).mean() + residual_bound.pow(2).mean()
    # physics_loss = residual_free.pow(2).mean() + residual_bound.pow(2).mean() + residual_plasma.pow(2).mean()

    total_loss = data_loss + lambda_phys * physics_loss
    # total_loss = data_loss + lambda_phys * physics_loss + lambda_ic * ic_loss
    return total_loss, {
        "train/data_loss": data_loss.item(),
        "train/physics_loss": physics_loss.item(),
        # "train/ic_loss": ic_loss.item(),
    }


def loss_ic(model: KineticsPINN, tensors: KineticTensors):
    # we can use the first few time points to estimate an initial value and compare the models first output
    return ic_loss
