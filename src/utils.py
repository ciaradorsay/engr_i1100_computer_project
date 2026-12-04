import os
import shutil
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
from natsort import natsorted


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
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=exist_ok)
        if clear_prior:
            clear_dir(path)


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
    total_time: np.float64,
    alpha: np.float64,
    n: int,
    x: np.ndarray,
    y: np.ndarray,
    y_max: np.float64,
    y_min: np.float64,
    save_path: Path,
):
    """Plot the current frame using matplotlib.
    Args:

        l (np.float64): Heat distribution over time.
        curr_time (np.float64): Current time.
        total_time (np.float64): Total time.
        alpha (np.float64): Alpha.
        n (int): Number of spatial points.
        x (np.float64): x coordinate.
        y (np.float64): y coordinate.
        y_max (np.float64): Max y coordinate.
        y_min (np.float64): Min y coordinate.
        save_path (Path): Path to save the animation.
    """

    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.set_xlabel("X position on -L, L [m]")
    ax.set_ylabel("Temperature in material [degrees C]")
    ax.set_title(
        f"Temperature distribution, N = {n}, alpha = {alpha} m**2/s\nTime: {curr_time} s\nL: {l} m, Duration: {total_time} s"
    )
    ax.set_xlim([-l, l])
    ax.set_ylim([set_min(y_min), set_max(y_max)])
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            save_path,
            f"L_{int(l)}_duration_{int(total_time)}_current_{int(curr_time)}.png",
        )
    )
    print(f"Saved L_{int(l)}_duration_{int(total_time)}_current_{int(curr_time)}.png")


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
