import sys
from pathlib import Path
from typing import Literal

import numpy as np

from src.constraints import stability_criterion_1d
from src.utils import alpha_of_T_extreme, alpha_of_T_iron, make_dir, plot_frame


class HeatEquationSolver:
    def __init__(
        self,
        alpha: np.float64,
        alpha_behavior: str,
        L: np.float64,
        total_time: np.float64,
        nx: int,
        nt: int,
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
        self.alpha_behavior = alpha_behavior
        self.alpha_0 = alpha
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

        # Generate spatial, heat 1D arrays
        self.x = np.linspace(self.L * -1, self.L, nx)

        # Heat distribution at t = 0
        self.u = self.H * (1 - (self.x / self.L) ** 2)
        self.apply_boundary_conditions()
        self.set_alpha_distribution()

        # Temperatures stay within the initial/boundary range, so the
        # largest alpha the run can reach is the max over that range.
        T_low = min(self.u.min(), self.bc_1, self.bc_2)
        T_high = max(self.u.max(), self.bc_1, self.bc_2)
        alpha_max = np.max(self.alpha_from_T(np.linspace(T_low, T_high, 200)))
        if self.method_time == "forward":
            stability_criterion_1d(delta_x=self.dx, delta_t=self.dt, alpha=alpha_max)

    def alpha_from_T(self, T):
        """Return thermal diffusivity [m^2/s] at temperature(s) T [degrees C]."""
        if self.alpha_behavior == "constant":
            return np.full_like(np.asarray(T, dtype=float), self.alpha_0)
        if self.alpha_behavior == "empirical":
            return alpha_of_T_iron(T)
        if self.alpha_behavior == "extreme":
            return alpha_of_T_extreme(T=T, H=self.H, alpha_0=self.alpha_0)
        raise ValueError(f"Unknown alpha_behavior: {self.alpha_behavior!r}")

    def set_alpha_distribution(self):
        """Update alpha at every grid point from the current temperature."""
        self.alpha = self.alpha_from_T(self.u)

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
        # Initialize alpha distribution
        self.set_alpha_distribution()
        for i in range(1, self.nx - 1):
            if self.alpha_behavior == "constant":
                d2u_dx2 = (self.u[i + 1] - 2 * self.u[i] + self.u[i - 1]) / self.dx**2
                u_new[i] = self.alpha[i] * self.dt * d2u_dx2 + self.u[i]
            else:
                alpha_right = 0.5 * (self.alpha[i] + self.alpha[i + 1])
                alpha_left = 0.5 * (self.alpha[i] + self.alpha[i - 1])
                flux_in = alpha_right * (self.u[i + 1] - self.u[i]) - alpha_left * (
                    self.u[i] - self.u[i - 1]
                )
                u_new[i] = self.u[i] + self.dt * flux_in / self.dx**2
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
