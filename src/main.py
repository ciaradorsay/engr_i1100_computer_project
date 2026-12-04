# Runs functions to numerically model heat transfer (linear, nonlinear), until the solution arrives at steady state.

import argparse
import sys
from pathlib import Path

import numpy as np

from src.solvers import HeatEquationSolver


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Arguments for modeling time evolution of heat in 1D.",
    )
    parser.add_argument(
        "-alpha",
        "--thermal_diffusivity",
        type=np.float64,
        default=1 * 10**-5,
        help="Thermal diffusivity [m**2/s].",
    )
    parser.add_argument(
        "-nx",
        "--n_spatial_points",
        type=int,
        default=20,
        help="Number of 1D spatial points.",
    )
    parser.add_argument(
        "-l",
        "--half_length_of_domain",
        type=int,
        default=1,
        help="1/2 total length of spatial domain, meters.",
    )
    parser.add_argument(
        "-total_time",
        "--total_simulation_time",
        type=int,
        default=100,
        help="Total length of simulation time, seconds.",
    )
    parser.add_argument(
        "-t_d",
        "--time_delta",
        type=np.float64,
        default=1,
        help="Duration of time evolution, in seconds.",
    )
    parser.add_argument(
        "-method_time",
        "--solver_method_time",
        choices=["forward", "backward"],
        default="forward",
        type=str,
        help="Finite difference method to use for solving heat equation with respect to time.",
    )
    parser.add_argument(
        "-method_space",
        "--solver_method_space",
        choices=["forward", "backward", "central"],
        default="central",
        type=str,
        help="Finite difference method to use for solving heat equation with respect to space.",
    )
    parser.add_argument(
        "-H",
        "--initial_amplitude",
        default=10,
        type=np.float64,
        help="Maximum amplitude of initial temperature profile.",
    )
    parser.add_argument(
        "-bc1",
        "--boundary_condition_1",
        default=0,
        type=np.float64,
        help="Left end boundary condition, degrees C.",
    )
    parser.add_argument(
        "-bc2",
        "--boundary_condition_2",
        default=0,
        type=np.float64,
        help="Right end boundary condition, degrees C.",
    )
    parser.add_argument(
        "-plot_path",
        "--path_to_save_plot",
        type=Path,
        help="Where to save plots locally.",
    )
    return parser.parse_args()


def main():
    # args = parse_arguments()
    #
    # # Print parameters
    # print(args)
    args = argparse.Namespace(
        thermal_diffusivity=1 * 10**-5,
        n_spatial_points=20,
        half_length_of_domain=1,
        total_simulation_time=3600 * 6,
        time_delta=60,
        solver_method_time="forward",
        solver_method_space="central",
        initial_amplitude=10,
        boundary_condition_1=0,
        boundary_condition_2=0,
        path_to_save_plot="/Users/ciaradorsay/Documents/Git_repos/engr_i1100_computer_project/plots",
    )

    # Initialize solver
    solver = HeatEquationSolver(
        alpha=args.thermal_diffusivity,
        L=args.half_length_of_domain,
        total_time=args.total_simulation_time,
        nx=args.n_spatial_points,
        nt=args.total_simulation_time / args.time_delta,
        method_time=args.solver_method_time,
        method_space=args.solver_method_space,
        H=args.initial_amplitude,
        bc_1=args.boundary_condition_1,
        bc_2=args.boundary_condition_2,
        plot_path=args.path_to_save_plot,
    )

    # Solve
    solver.solve()

    # Plot, animate
    solver.visualize_solution()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting cleanly.")
        sys.exit(1)
