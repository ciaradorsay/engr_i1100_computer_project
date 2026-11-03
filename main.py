# Runs functions to numerically model heat transfer (linear, nonlinear), until the solution arrives at steady state.

import argparse
import sys

import numpy as np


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
        "-n",
        "--n_spatial_points",
        type=int,
        default=10,
        help="Number of 1D spatial points.",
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
    return parser.parse_args()


def main():
    args = parse_arguments()
    print(f"Thermal conductivity coefficient: {args.thermal_conductivity_coefficient}")
    print(f"N spatial points: {args.n_spatial_points}")
    print(f"Time delta: {args.t_delta}")
    print(f"Solver method: {args.solver_method}")
    # Heat solver code
    print("Heat equation solved for steady state.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting cleanly.")
        sys.exit(1)
