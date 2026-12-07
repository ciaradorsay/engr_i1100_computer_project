"""
Run two HeatEquationSolver instances (src.solvers) side by side, one with
alpha_behavior="empirical" (alpha_of_T_iron) and one with "extreme"
(alpha_of_T_extreme), on the same grid and the same time step.

Both solvers are advanced in lockstep with their own .step() method, so every
saved profile in the two histories is at exactly the same time. Each run is
marked as reaching steady state when max|u - u_steady| <= SS_FRAC * H.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.solvers import HeatEquationSolver

# ---------------- parameters ----------------
L = 1.0  # half-length [m]
H = 2.0  # initial amplitude [C]
BC_1 = BC_2 = 0.0  # end temperatures [C]
NX = 101  # grid points
ALPHA_0 = 2.5e-5  # [m^2/s], used by the "extreme" model: alpha = ALPHA_0 (T/H)^3
SS_FRAC = 1e-3  # steady state when max|u - steady| <= 0.1% of H
T_MAX = 6.0e5  # hard stop [s] (~167 h), in case a run never reaches steady state
SAFETY = 0.9  # fraction of the explicit stability limit dt <= dx^2 / (2 alpha_max)
N_SAVE = 400  # approximate number of saved profiles per history

SCENARIOS = {"iron": "empirical", "extreme": "extreme", "constant": "constant"}


def make_solver(behavior, dt):
    nt = int(np.ceil(T_MAX / dt))
    return HeatEquationSolver(
        alpha=ALPHA_0,
        alpha_behavior=behavior,
        L=L,
        total_time=nt * dt,
        nx=NX,
        nt=nt,
        method_time="forward",
        method_space="central",
        H=H,
        bc_1=BC_1,
        bc_2=BC_2,
        plot_path=Path("plots") / behavior,
    )


def stable_dt():
    """Largest dt that keeps BOTH explicit runs stable (shared time base)."""
    dx = 2 * L / (NX - 1)
    T = np.linspace(min(BC_1, BC_2, 0.0), H, 200)
    alpha_max = 0.0
    for behavior in SCENARIOS.values():
        probe = make_solver(behavior, dt=1e-6)  # tiny dt just to build the object
        alpha_max = max(alpha_max, np.max(probe.alpha_from_T(T)))
    return SAFETY * dx**2 / (2 * alpha_max)


def run_lockstep():
    dt = stable_dt()
    solvers = {name: make_solver(b, dt) for name, b in SCENARIOS.items()}
    steady = np.linspace(BC_1, BC_2, NX)
    tol = SS_FRAC * H

    n_max = int(np.ceil(T_MAX / dt))
    save_every = max(1, n_max // N_SAVE)
    times, hist = [0.0], {k: [s.u.copy()] for k, s in solvers.items()}
    t_ss = {k: None for k in solvers}

    for n in range(1, n_max + 1):
        t = n * dt
        for k, s in solvers.items():
            s.step()
            if t_ss[k] is None and np.max(np.abs(s.u - steady)) <= tol:
                t_ss[k] = t
        if n % save_every == 0:
            times.append(t)
            for k, s in solvers.items():
                hist[k].append(s.u.copy())
        if all(v is not None for v in t_ss.values()):
            break

    if times[-1] != t:  # always keep the final state
        times.append(t)
        for k, s in solvers.items():
            hist[k].append(s.u.copy())

    x = next(iter(solvers.values())).x
    return dt, np.array(times), x, {k: np.array(v) for k, v in hist.items()}, t_ss


if __name__ == "__main__":
    dt, t, x, hist, t_ss = run_lockstep()
    np.savez("alpha_scenarios_history.npz", t=t, x=x, **hist)

    print(
        f"dt = {dt:.3f} s, saved {len(t)} profiles, final t = {t[-1]:,.0f} s ({t[-1] / 3600:.1f} h)"
    )
    for k, ts in t_ss.items():
        peak = np.max(np.abs(hist[k][-1]))
        if ts is None:
            print(
                f"{k:>8}: NOT steady by T_MAX; peak at end = {peak:.4f} C ({100 * peak / H:.2f}% of H)"
            )
        else:
            print(f"{k:>8}: steady state at t = {ts:,.0f} s = {ts / 3600:.2f} h")

    # ---------- 3D difference surfaces ----------
    th = t / 3600
    TT, XX = np.meshgrid(th, x, indexing="ij")
    diffs = {
        "Extreme - Empirical [Iron]": hist["extreme"] - hist["iron"],
        f"Empirical [Iron] - constant (alpha_0 = {ALPHA_0:g})": hist["iron"]
        - hist["constant"],
    }
    fig = plt.figure(figsize=(14, 6))
    for i, (title, D) in enumerate(diffs.items(), start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        lim = np.max(np.abs(D)) or 1.0
        ax.plot_surface(
            TT,
            XX,
            D,
            cmap="coolwarm",
            vmin=-lim,
            vmax=lim,
            rstride=1,
            cstride=1,
            linewidth=0,
        )
        ax.set(
            xlabel="Run time [h]",
            ylabel="1D domain [m]",
            zlabel="Temperature diff [C]",
            title=title,
        )
        ax.view_init(elev=25, azim=-75)
        ax.xaxis.labelpad = 10
        ax.yaxis.labelpad = 10
        ax.zaxis.labelpad = 10
    fig.subplots_adjust(left=0.0, right=0.95, wspace=-0.2)
    plt.savefig("alpha_scenarios_3d.png", dpi=150, bbox_inches="tight")
