import os
import shutil
from pathlib import Path

import imageio.v3 as iio
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from natsort import natsorted

from src.constants import KELVIN


def clear_dir(path: Path):
    """Clear out the directory.
    Args:
        path (Path): Path to the directory.
    """
    shutil.rmtree(path)


def make_dir(path, exist_ok=True, clear_prior=False):
    """Make a directory if it doesn't exist.
    Args:

        path (Path): Path to the directory.
        exist_ok (bool, optional): Whether the directory should exist. Defaults to True.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if clear_prior:
        for old_frame in path.glob("*.png"):
            old_frame.unlink()


def collect_frame_paths(plots_path: Path) -> list[Path]:
    """Collect all frame paths from a directory.
    Args:
        plots_path (Path): Path to the directory.
    """
    contents = os.listdir(plots_path)
    png_paths = [os.path.join(plots_path, f) for f in contents if f.endswith(".png")]
    return natsorted(png_paths)


def set_min(value: np.float64, margin: np.float64 = 0.1) -> np.float64:
    """Generate minimum value for plot bounds.
    Args:
        value (np.float64): Min value of array.
        margin (np.float64): Margin of array.
    """
    return value - value * margin


def set_max(value: np.float64, margin: np.float64 = 0.1) -> np.float64:
    """Generate maximum value for plot bounds.
    Args:
        value (np.float64): Max value of array.
        margin (np.float64): Margin of array.
    """
    return value + value * margin


def plot_frame(
    l: np.float64,
    curr_time: np.float64,
    curr_index: int,
    history: list,
    total_time: np.float64,
    alpha: np.float64 | np.ndarray[np.float64],
    n: int,
    x: np.ndarray,
    y_max: np.float64,
    y_min: np.float64,
    save_path: Path,
):
    """Plot all profiles up to the current time step, newest darkest.

    Args:
        l (np.float64): Half-length of the spatial domain [m].
        curr_time (np.float64): Current time [s].
        curr_index (int): Index of the current time step in history.
        history (list): Temperature profiles, one per recorded time step.
        total_time (np.float64): Total simulation time [s].
        alpha (np.float64): Thermal diffusivity [m^2/s].
        n (int): Number of spatial points.
        x (np.ndarray): Spatial grid.
        y_max (np.float64): Max y value for the axis.
        y_min (np.float64): Min y value for the axis.
        save_path (Path): Directory to save the frame in.
    """
    cmap = mpl.colormaps["Blues"]

    # Set alpha for label
    if type(alpha) == np.ndarray:
        alpha_label = f"{alpha.min():.6e}, {alpha.max():.6e}"
    if type(alpha) == np.float64:
        alpha_label = f"{alpha}"

    # One shade per profile: oldest lightest, current (curr_index) darkest.
    # Starting at 0.2 keeps the oldest lines from fading to near-white.
    shades = np.linspace(0.2, 1.0, curr_index + 1)

    fig, ax = plt.subplots()
    for i in range(curr_index + 1):
        is_current = i == curr_index
        ax.plot(
            x,
            np.asarray(history[i]),
            color=cmap(shades[i]),
            linewidth=2.0 if is_current else 0.25,
        )

    ax.set_xlabel("X position on -L, L [m]")
    ax.set_ylabel("Temperature in material [degrees C]")
    ax.set_title(
        f"Temperature distribution, N = {n}\nalpha = {alpha_label} m**2/s\n"
        f"Time: {curr_time} s\nL: {l} m, Duration: {total_time} s"
    )
    ax.set_xlim([-l, l])
    ax.set_ylim([set_min(y_min), set_max(y_max)])
    ax.grid(True)
    fig.tight_layout()

    filename = f"L_{int(l)}_duration_{int(total_time)}_current_{int(curr_time)}.png"
    fig.savefig(os.path.join(save_path, filename))
    plt.close(fig)
    print(f"Saved {filename}")


def make_animation(plots_path: Path):
    """Make an animation.
    Args:
        plots_path (Path): Path to the directory.
    """

    frame_paths = collect_frame_paths(plots_path)
    images = [iio.imread(filename) for filename in frame_paths]

    iio.imwrite(
        os.path.join(plots_path, "animation.gif"),
        images,
        duration=len(frame_paths) * 0.25,
        loop=0,
    )
    print("Saved animation gif")


def alpha_of_T_iron(
    T: np.float64 | np.ndarray[np.float64],
    A: np.float64 = 1267.54,
    B: np.float64 = 0.7470,
    C: np.float64 = 83.82,
) -> np.float64:
    """Thermal diffusivity of iron [m^2/s]; valid for about -173 to 727 °C.
    Args:
        T (np.float64): Local temperature [degrees C].
        A (np.float64): Multiplicative coefficient of exponential fit.
        B (np.float64): Exponential coefficient of exponential fit.
        C (np.float64): Offset of exponential fit.
    Returns:
        alpha (np.float64): Thermal diffusivity [m^2/s].
    """
    return np.log(A / (T + KELVIN - C)) / B * 1e-5


def alpha_of_T_extreme(
    T: np.float64 | np.ndarray[np.float64],
    H: np.float64,
    alpha_0: np.float64,
    power: np.float64 = 3,
) -> np.float64:
    """Thermal diffusivity of non-physical material.
    Args:
        T (np.float64): Local temperature [degrees C].
        power (np.float64): Power of T dependency.
    Returns:
        alpha (np.float64): Thermal diffusivity [m^2/s].
    """
    return alpha_0 * (T / H) ** power
