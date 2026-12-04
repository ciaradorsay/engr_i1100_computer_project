import numpy as np


def stability_criterion_1d(
    delta_x: np.float64, delta_t: np.float64, alpha: np.float64
) -> None:
    """
    Stability for discrete 1D heat equation (finite difference method).

    This function takes a spatial interval, time interval, and thermal conductivity (alpha) and raises an error if their combination does not satisfy the constraints.

    Args:
        delta_x (float): Spatial interval [m].
        delta_t (float): Time interval [s].
        alpha (float): Thermal conductivity [W/m*K].

    Returns:
        None

    Raises:
        ValueError: If stability criterion not met.
    """
    print(delta_t, (delta_x**2 / (2 * alpha)))
    if delta_t <= (delta_x**2 / (2 * alpha)):
        print("Stability criterion met.")
    else:
        raise ValueError("Stability criterion for 1D heat equation not met.")
