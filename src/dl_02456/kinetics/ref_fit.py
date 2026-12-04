import numpy as np
from scipy import interpolate, optimize

from dl_02456.kinetics.data import Examination


def fit_reference_model(
    exam: Examination,
    region_name: str,
    blood_vol_frac: float = 0.05,
    step: float = 1 / 30,
    initial_rate_constants: tuple[float, float, float, float] = (
        0.05,
        0.05,
        0.05,
        0.05,
    ),  # start parameters for interp
):
    """From Examination fitting the reference kinetic model for network."""
    grid = np.arange(exam.plasma.time[0], exam.plasma.time[-1] + 0.5 * step, step)
    plasma = exam.plasma.eval(grid)
    whole_blood = exam.whole_blood.eval(grid)
    valid = exam.valid_frame_mask(region_name)
    frame_mid = exam.frame_mid[valid]
    measured = exam.region_activity_curve(region_name)[valid]

    def pred(rate_consts: np.ndarray) -> np.ndarray:
        K1, k2, k3, Ki = rate_consts
        k3 = Ki * k2 / (K1 - Ki)  # test for slope fit to make k3 and k2 improve
        impulse_response = K1 * k3 / (k2 + k3) + K1 * k2 / (k2 + k3) * np.exp(-(k2 + k3) * grid)
        tissue = step * np.convolve(plasma, impulse_response)[: grid.size]
        curve = (
            1 - blood_vol_frac
        ) * tissue + blood_vol_frac * whole_blood  # measured pet signam Cm
        return interpolate.PchipInterpolator(grid, curve, extrapolate=True)(frame_mid)  # min

    result = optimize.least_squares(
        lambda p: pred(p) - measured, x0=initial_rate_constants, method="lm"
    )
    mse = (result.fun @ result.fun) / (measured.size - 3)
    covariance = mse * np.linalg.inv(result.jac.T @ result.jac)
    K1, k2, k3 = result.x  # rate constantss
    return {
        "K1": K1,
        "k2": k2,
        "k3": k3,
        # "Ki": K1 * k3 / (k2 + k3),
        "mse": mse,
        "relative_standard_error": np.sqrt(np.diag(covariance)) / result.x,  # matlab "Cov_*"
    }
