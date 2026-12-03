"""Functions to verify our analytical gradients from 2.3 for task 2.4."""

import torch

from dl_02456.models import ParameterGradients, SingleHiddenLayerNetwork, build_model
from dl_02456.oscillator.config import OscillatorConfig
from dl_02456.oscillator.data import generate_collocation_times, generate_training_data
from dl_02456.oscillator.losses import combined_loss, loss_data, loss_ic, loss_phys


def compute_loss(
    loss_term: str,
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    config: OscillatorConfig,
) -> tuple[torch.Tensor, ParameterGradients]:
    """Return one loss term and its analytical gradients."""
    params = config.oscillator_params

    match loss_term.lower():
        case "total":
            return combined_loss(
                model, t_data, x_data, t_colloc, params, config.lambda_phys, config.lambda_ic
            )
        case "data":
            return loss_data(model, t_data, x_data)
        case "physics":
            return loss_phys(model, t_colloc, params)
        case "initial_condition":
            return loss_ic(model)

    raise ValueError(f"Unknown loss term: {loss_term}")


def estimate_grad_finite_diff(
    loss_term: str,
    param_name: str,
    model: SingleHiddenLayerNetwork,
    t_data: torch.Tensor,
    x_data: torch.Tensor,
    t_colloc: torch.Tensor,
    config: OscillatorConfig,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    """Estimate dL/d`param` entry by entry with the central diff from eq. 8."""
    parameter = getattr(model, param_name)
    gradient = torch.zeros_like(parameter)

    with torch.no_grad():
        # view(-1) made this work. I'm still not completely sure why
        flat_parameter = parameter.view(-1)
        flat_gradient = gradient.view(-1)

        for i in range(len(flat_parameter)):
            original_value = flat_parameter[i].item()
            # computing loss
            flat_parameter[i] = original_value + epsilon
            loss_plus, _ = compute_loss(loss_term, model, t_data, x_data, t_colloc, config)

            flat_parameter[i] = original_value - epsilon
            loss_minus, _ = compute_loss(loss_term, model, t_data, x_data, t_colloc, config)

            # Assign the original value instead of adding epsilon back so it is restored exactly as it was
            flat_parameter[i] = original_value

            flat_gradient[i] = (loss_plus - loss_minus) / (2 * epsilon)

    return gradient


def compute_relative_errors(
    analytical: torch.Tensor, numerical: torch.Tensor
) -> tuple[float, float, float]:
    """Return the largest and the median element wise relative error and the norm wise relative error."""
    difference = (analytical - numerical).abs()
    largest = torch.maximum(analytical.abs(), numerical.abs())
    elementwise_errors = difference / largest.clamp_min(1e-12)  # avoid division by 0
    normwise_error = difference.norm() / analytical.norm()

    return (
        elementwise_errors.max().item(),
        elementwise_errors.median().item(),
        normwise_error.item(),
    )


def run_gradient_verification(
    config: OscillatorConfig,
    seed: int,
    epsilon: float = 1e-5,
    dtype: torch.dtype = torch.float64,
) -> list[dict]:
    """
    Compare analytical and finite-difference gradients for a randomly initialised network.

    Returns one dictionary per combination of loss term and parameter.
    """
    previous_dtype = torch.get_default_dtype()
    loss_terms = ("total", "data", "physics", "initial_condition")

    # build the network and the points in float64 and convert them to `dtype` afterwards
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    model = build_model(config)
    t_data, x_data = generate_training_data(
        config.point_count,
        config.training_interval,
        config.oscillator_params,
        config.sampling_method,
        seed,
    )
    t_colloc = generate_collocation_times(
        config.collocation_point_count,
        config.inference_interval,
        torch.Generator().manual_seed(seed),
    )

    # the losses create new tensors with the default dtype so the default dtype has to match the model
    torch.set_default_dtype(dtype)
    model = model.to(dtype)
    t_data = t_data.to(dtype)
    x_data = x_data.to(dtype)
    t_colloc = t_colloc.to(dtype)

    results = []
    for loss_term in loss_terms:
        with torch.no_grad():
            loss_value, analytical_gradients = compute_loss(
                loss_term, model, t_data, x_data, t_colloc, config
            )

        for parameter_name in ("W1", "b1", "W2", "b2"):
            analytical = getattr(analytical_gradients, parameter_name)
            numerical = estimate_grad_finite_diff(
                loss_term, parameter_name, model, t_data, x_data, t_colloc, config, epsilon
            )
            if analytical.shape != numerical.shape:
                raise ValueError(
                    f"{parameter_name}: analytical gradient has shape {tuple(analytical.shape)}, but the parameter has shape {tuple(numerical.shape)}."
                )
            # stats
            max_error, median_error, normwise_error = compute_relative_errors(analytical, numerical)
            results.append(
                {
                    "loss_term": loss_term,
                    "parameter": parameter_name,
                    "loss_value": loss_value.item(),
                    "gradient_norm": analytical.norm().item(),
                    "max_elementwise_error": max_error,
                    "median_elementwise_error": median_error,
                    "normwise_error": normwise_error,
                    "analytical_gradient": analytical,
                    "numerical_gradient": numerical,
                }
            )

    torch.set_default_dtype(previous_dtype)
    return results
