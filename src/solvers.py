from pathlib import Path
from typing import Literal

import numpy as np

from constraints import stability_criterion_1d
from utils import make_animation, make_dir, plot_frame


class HeatEquationSolver:
    def __init__(
        self,
        alpha: np.float64 | np.ndarray[np.float64],
        L: np.float64,
        T: np.float64,
        nx: np.float64,
        nt: np.float64,
        solver_method: Literal["euler", "finite_difference"],
        H: np.float64,
        bc_1: np.float64,
        bc_2: np.float64,
        plot_path: Path,
        u: np.ndarray[np.float64] | None = None,
    ):
        """
        Initialize the 1D Heat Equation solver.

        Parameters:
            alpha (float or np.ndarray): Thermal diffusivity constant or spatial 1D array of length nx
            L (float): Length of half of the spatial domain
            T (float): Total simulation time
            nx (float): Number of spatial grid points
            nt (float): Number of time steps
            solver_method (Literal["euler", "finite_difference"]): Which solver to use
            H (float): Amplitude of initial heat profile.
            bc_1 (np.float64): First boundary condition
            bc_2 (np.float64): Second boundary condition
            plot_path (Path): Where to save the plot
            u (np.ndarray): Initial temperature distribution, if provided
        """
        self.alpha = alpha
        self.L = L
        self.total_L = self.L * 2
        self.T = T
        self.nx = nx
        self.nt = nt
        self.solver_type = solver_method
        self.H = H
        self.bc_1 = bc_1
        self.bc_2 = bc_2
        self.plot_path = plot_path
        self.history = None
        self.times = None

        self.dx = self.total_L / (nx - 1)
        self.dt = T / nt

        # Generate spatial, heat 1D arrays
        self.x = np.linspace(self.L * -1, self.L, nx)
        self.u = u

        stability_criterion_1d(delta_x=self.dx, delta_t=self.dt, alpha=self.alpha)

    def set_initial_condition(self):
        """Set the initial temperature distribution u(x, 0). Use equation from project handout."""
        if self.u is None:
            self.u = self.H * (1 - (self.x / self.L) ** 2)

    def apply_constant_boundary_conditions(self):
        """Enforce constant boundary conditions."""
        self.u[0] = self.bc_1
        self.u[-1] = self.bc_2

    def step(self):
        """Advance the solution by a single time step using Forward Euler."""
        u_new = self.u.copy()
        # Vectorized or loop update for interior grid points
        for i in range(1, self.nx - 1):
            u_new[i] = self.u[i] + self.r * (
                self.u[i + 1] - 2.0 * self.u[i] + self.u[i - 1]
            )

        self.u = u_new
        self.apply_boundary_conditions()

    def solve(self, plot_interval=None):
        """Run the simulation for all time steps."""
        history = [self.u.copy()]
        times = [0.0]

        for n in range(1, self.nt + 1):
            self.step()
            if plot_interval and n % plot_interval == 0:
                history.append(self.u.copy())
                times.append(n * self.dt)

        # Set history, times
        self.history = history
        self.times = times
        return np.array(self.x), np.array(self.history), np.array(self.times)

    def visualize_solution(self):
        """Plot the solution as it evolves over time; save as GIF."""
        make_dir(self.plot_path)
        for t in range(len(self.times)):
            plot_frame(
                l=self.L,
                curr_time=np.array(self.times[t]),
                total_time=self.T,
                x=np.array(self.x),
                y=np.array(self.u[t]),
                y_min=np.array(self.u).min(),
                y_max=np.array(self.u).max(),
                save_path=self.plot_path,
            )
        make_animation(self.plot_path)
