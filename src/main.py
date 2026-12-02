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
        "-k",
        "--thermal_conductivity_coefficient",
        type=np.float,
        default=1,
        help="Thermal conductivity coefficient.",
    )
    parser.add_argument(
        "-nx",
        "--n_spatial_points",
        type=int,
        default=10,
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
        "-T",
        "--total_simulation_time",
        type=int,
        default=100,
        help="Total length of simulation time, seconds.",
    )
    parser.add_argument(
        "-t_d",
        "--time_delta",
        type=np.float,
        default=5,
        help="Duration of time evolution, in seconds.",
    )
    parser.add_argument(
        "-method",
        "--solver_method",
        options=["euler", "finite_difference"],
        default="euler",
        type=str,
        help="Solver to use for solving heat equation.",
    )
    parser.add_argument(
        "-H",
        "--initial_amplitude",
        default=1,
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
    args = parse_arguments()

    # Print parameters
    print(f"Thermal conductivity coefficient: {args.thermal_conductivity_coefficient}")
    print(f"N spatial points: {args.n_spatial_points}")
    print(f"Time delta: {args.t_delta}")
    print(f"Solver method: {args.solver_method}")

    # Initialize solver
    solver = HeatEquationSolver(
        alpha=args.thermal_conductivity_coefficient,
        L=args.half_length_of_domain,
        T=args.total_simulation_time,
        nx=args.n_spatial_points,
        nt=args.total_simulation_time / args.t_delta,
        solver_method=args.solver_method,
        H=args.initial_amplitude,
        bc_1=args.boundary_condition_1,
        bc_2=args.boundary_condition_2,
    )

    # Solve
    # Unpack x, times, history for plotting
    solver.solve()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting cleanly.")
        sys.exit(1)
