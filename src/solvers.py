import sys
from pathlib import Path
from typing import Literal

import numpy as np

from src.constraints import stability_criterion_1d
from src.utils import make_dir, plot_frame


class HeatEquationSolver:
    def __init__(
        self,
        alpha: np.float64 | np.ndarray[np.float64],
        L: np.float64,
        total_time: np.float64,
        nx: np.float64,
        nt: np.float64,
        method_time: Literal["forward", "backward"],
        method_space: Literal["forward", "backward", "central"],
        H: np.float64,
        bc_1: np.float64,
        bc_2: np.float64,
        plot_path: Path,
    ):
        """
        Initialize the 1D Heat Equation solver.

        Parameters:
            alpha (float or np.ndarray): Thermal diffusivity constant or spatial 1D array of length nx
            L (float): Length of half of the spatial domain
            total_time (float): Total simulation time
            nx (float): Number of spatial grid points
            nt (float): Number of time steps
            method_space (Literal["forward", "backward", "central"]): Finite difference method space
            method_time (Literal["forward", "backward"]): Finite difference method time
            H (float): Amplitude of initial heat profile.
            bc_1 (np.float64): First boundary condition
            bc_2 (np.float64): Second boundary condition
            plot_path (Path): Where to save the plot
            u (np.ndarray): Initial temperature distribution, if provided
        """
        self.alpha = alpha
        self.L = L
        self.total_L = self.L * 2
        self.total_time = total_time
        self.nx = nx
        self.nt = nt
        self.method_time = method_time
        self.method_space = method_space
        self.H = H
        self.bc_1 = bc_1
        self.bc_2 = bc_2
        self.plot_path = plot_path
        self.history = None
        self.times = None

        self.dx = self.total_L / (nx - 1)
        self.dt = total_time / nt
        self.r = (self.alpha * self.dt) / self.dx**2

        # Generate spatial, heat 1D arrays
        self.x = np.linspace(self.L * -1, self.L, nx)

        # Heat distribution at t = 0
        self.u = self.H * (1 - (self.x / self.L) ** 2)

        stability_criterion_1d(delta_x=self.dx, delta_t=self.dt, alpha=self.alpha)

    def set_initial_condition(self):
        """Set the initial temperature distribution u(x, 0). Use equation from project handout."""
        if self.u is None:
            self.u = self.H * (1 - (self.x / self.L) ** 2)

    def apply_boundary_conditions(self):
        """Enforce constant boundary conditions."""
        self.u[0] = self.bc_1
        self.u[-1] = self.bc_2

    def step(self):
        """Advance the solution by a single time step. Central -> space, forward -> time"""
        u_new = self.u.copy()
        for i in range(1, self.nx - 1):
            d2u_dx2 = (self.u[i + 1] - 2 * self.u[i] + self.u[i - 1]) / self.dx**2
            u_new[i] = self.alpha * self.dt * d2u_dx2 + self.u[i]
        self.u = u_new
        self.apply_boundary_conditions()

    def solve(self):
        """Run the simulation for all time steps."""
        history = [self.u.copy()]
        times = [0.0]

        for n in range(1, int(self.nt) + 1):
            self.step()
            history.append(self.u.copy())
            times.append(n * self.dt)

        # Set history, times
        self.history = history
        self.times = times

    def generate_unique_identifier(self):
        return f"L_{int(self.L)}_nx{int(self.nx)}_duration_{int(self.total_time)}"

    def visualize_solution(self):
        """Plot the solution as it evolves over time; save as GIF."""
        make_dir(self.plot_path, clear_prior=True)
        y_min = np.array(self.history).min()
        y_max = np.array(self.history).max()
        print(f"Plotting solution in {self.plot_path}")
        for t in range(len(self.times)):
            steady = np.linspace(self.bc_1, self.bc_2, self.nx)
            if np.allclose(self.history[t], steady, atol=0.005):
                print(
                    f"Steady state solution reached at {np.float64(self.times[t])} seconds."
                )
                sys.exit()
            else:
                print(np.round(self.history[t], 2))
                plot_frame(
                    l=self.L,
                    curr_time=np.float64(self.times[t]),
                    curr_index=t,
                    history=self.history,
                    total_time=self.total_time,
                    alpha=self.alpha,
                    n=self.nx,
                    x=np.array(self.x),
                    y_min=y_min,
                    y_max=y_max,
                    save_path=self.plot_path,
                )
