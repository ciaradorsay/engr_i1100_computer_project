"""
Convergence study for the series solution of
    u_t = k u_xx,  -L <= x <= L,  u(+-L, t) = 0,  u(x, 0) = H [1 - (x/L)^2]

At a single fixed time t, N (number of terms) is increased in a constant step
until the profile stops changing: max |u_N - u_{N-step}| < tol.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

H = 2  # initial amplitude
L = 1.0  # half-length of the domain
k = 2.3e-5  # thermal diffusivity


def f(x):
    """Initial condition."""
    return H * (1 - (x / L) ** 2)


def B_analytic(n):
    """Zero for even n because f(x) is even."""
    if n % 2 == 0:
        return 0.0
    return 32 * H * (-1) ** ((n - 1) // 2) / (n**3 * np.pi**3)


def u(x, t, N):
    """Partial sum of the series using terms n = 1..N."""
    total = np.zeros_like(x, dtype=float)
    for n in range(1, N + 1):
        a = n * np.pi / (2 * L)
        phi = np.cos(a * x) if n % 2 else np.sin(a * x)
        total += B_analytic(n) * phi * np.exp(-k * a**2 * t)
    return total


def convergence_study(t, step, tol, Nmax, x):
    """Increase N by `step` until successive profiles differ by less than tol."""
    Ns, profiles, changes = [1], [u(x, t, 1)], [np.nan]
    N = 1
    while N + step <= Nmax:
        N += step
        new = u(x, t, N)
        change = np.max(np.abs(new - profiles[-1]))
        Ns.append(N)
        profiles.append(new)
        changes.append(change)
        if change < tol:
            return Ns, profiles, changes, True
    return Ns, profiles, changes, False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--t", type=float, default=0.0, help="fixed time")
    p.add_argument(
        "--step",
        type=int,
        default=2,
        help="increment in N (2 skips the zero even terms)",
    )
    p.add_argument(
        "--tol", type=float, default=1e-4, help="convergence tolerance on max |change|"
    )
    p.add_argument("--Nmax", type=int, default=201, help="largest N to try")
    args = p.parse_args()

    x = np.linspace(-L, L, 401)
    Ns, profiles, changes, converged = convergence_study(
        args.t, args.step, args.tol, args.Nmax, x
    )

    print(f"t = {args.t}, step = {args.step}, tol = {args.tol:g}")
    print(f"{'N':>5} {'max|u_N - u_prev|':>20}")
    for N, c in zip(Ns, changes):
        print(f"{N:>5} {'-' if np.isnan(c) else f'{c:.3e}':>20}")
    status = (
        f"converged at N = {Ns[-1]}"
        if converged
        else f"NOT converged by Nmax = {args.Nmax}"
    )
    print(status)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.cm.viridis(np.linspace(0, 1, len(Ns)))
    for N, prof, col in zip(Ns, profiles, cmap):
        ax1.plot(x, prof, color=col, lw=1.2, label=f"N = {N}")
    if args.t == 0:
        ax1.plot(x, f(x), "k--", lw=1.5, label="f(x) exact")
    ax1.set(
        xlabel="x",
        ylabel="u(x, t)",
        title=f"Temperature profile at t = {args.t} [s] for increasing n",
    )
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    ax2.semilogy(Ns[1:], changes[1:], "o-")
    ax2.axhline(args.tol, color="r", ls="--", label=f"tol = {args.tol:g}")
    ax2.set(xlabel="N", ylabel="max |u_N - u_(N-step)|", title=status)
    ax2.legend()
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig("heat_convergence.png", dpi=150, bbox_inches="tight")
    print("Saved plot to heat_convergence.png")
