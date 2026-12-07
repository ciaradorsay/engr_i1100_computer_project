import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# Engineering ToolBox: iron properties vs temperature (rows with all three values)
T = np.array([100, 150, 200, 250, 300, 400, 600, 800, 1000], dtype=float)  # K
rho = np.array([7900, 7890, 7880, 7870, 7860, 7830, 7760, 7690, 7650.0])  # kg/m^3
c = np.array([216, 324, 384, 422, 450, 491, 555, 692, 1034.0])  # J/(kg K)
k = np.array([134, 104, 94, 87, 80, 70, 55, 43, 32.0])  # W/(m K)

alpha = k / (rho * c)  # m^2/s
a = alpha * 1e5  # fit in units of 1e-5 m^2/s to keep the numbers well scaled


def model(x, A, B, C):
    """Exponential decay with offset: T = A exp(-B a) + C."""
    return A * np.exp(-B * x) + C


(A, B, C), _ = curve_fit(model, a, T, p0=(1000, 0.5, 100))
T_fit = model(a, A, B, C)
r2 = 1 - np.sum((T - T_fit) ** 2) / np.sum((T - T.mean()) ** 2)

a_smooth = np.linspace(a.min(), a.max(), 300)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(a, T, "o", color="tab:blue", label="Data (k / ρc)", zorder=3)
ax.plot(
    a_smooth, model(a_smooth, A, B, C), "-", color="tab:orange", label="Exponential fit"
)
ax.text(
    0.97,
    0.95,
    rf"$T = {A:.0f}\,e^{{-{B:.3f}\,\alpha}} + {C:.1f}$"
    "\n"
    rf"$\alpha$ in $10^{{-5}}$ m$^2$/s,  $R^2 = {r2:.4f}$",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.7"},
)
ax.set_xlabel(r"Thermal diffusivity $\alpha$ [$10^{-5}$ m$^2$/s]")
ax.set_ylabel("Temperature $T$ [K]")
ax.set_title("Temperature vs thermal diffusivity for iron")
ax.grid(True, alpha=0.4)
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig("iron_T_vs_alpha_fit.png", dpi=300)
print(f"A={A:.2f}, B={B:.4f}, C={C:.2f}, R2={r2:.4f}")
