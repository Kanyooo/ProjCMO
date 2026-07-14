import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm


# ============================================================
# Experiment 3:
# Residual-square geometry and gain effects
#
# Problem:
#     min_x 0.5 ||x - c||^2
#     s.t.  g(x) = x1^2 + x2 - 1 <= 0
#
# c = (0, 2)
#
# KKT point:
#     x*      = (0, 1)
#     lambda* = 1
#     s*      = 0
#
# Residual-regularized slack-lifted flow:
#     r          = g(x) + s
#     dx/dt      = -(x-c) - lambda grad g(x) - k r grad g(x)
#     dlambda/dt = Pi_T(lambda)(rho r)
#     ds/dt      = Pi_T(s)(-lambda - k r)
#
# Residual-square Schur-complement curvature:
#     B(x,s) = I + k r(x,s) Hess g(x)
#
# Since Hess g = [[2,0],[0,0]],
#     lambda_min(B) = min{1 + 2 k r(x,s), 1}.
# ============================================================


# ----------------------------
# Output directory
# ----------------------------
OUT_DIR = "fig_exp3_residual_square_geometry"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------
# SICON-style plotting setup
# ----------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})


# ----------------------------
# Colors
# ----------------------------
gain_colors = {
    0.25: "#0072B2",  # blue
    0.50: "#009E73",  # green
    2.00: "#D55E00",  # vermillion
    5.00: "#CC79A7",  # purple
}


# ----------------------------
# Problem data
# ----------------------------
mu = 1.0
c = np.array([0.0, 2.0], dtype=float)

x_star = np.array([0.0, 1.0], dtype=float)
lambda_star = 1.0
s_star = 0.0

rho = 1.0


def g_fun(x):
    return x[0] ** 2 + x[1] - 1.0


def grad_g(x):
    return np.array([2.0 * x[0], 1.0], dtype=float)


def lambda_min_B(x, s, k):
    """
    B(x,s) = I + k (g(x)+s) Hess g(x),
    Hess g = diag(2,0).
    """
    r = g_fun(x) + s
    return min(1.0 + 2.0 * k * r, 1.0)


def phi_A(x, s, k):
    """
    Augmented primal-slack energy without multiplier term:
        Phi_A = 0.5 ||x-c||^2 + 0.5 k (g(x)+s)^2.
    """
    r = g_fun(x) + s
    return 0.5 * np.sum((x - c) ** 2) + 0.5 * k * r ** 2


# ----------------------------
# Projected regularized dynamics
# ----------------------------
def projected_rhs_regularized(z, k):
    """
    z = [x1, x2, lambda, s]
    """
    x = z[0:2]
    lam = z[2]
    s = z[3]

    r = g_fun(x) + s
    gg = grad_g(x)

    dx = -(x - c) - lam * gg - k * r * gg

    lam_input = rho * r
    if lam > 0.0:
        dlam = lam_input
    else:
        dlam = max(lam_input, 0.0)

    s_input = -lam - k * r
    if s > 0.0:
        ds = s_input
    else:
        ds = max(s_input, 0.0)

    return np.array([dx[0], dx[1], dlam, ds], dtype=float)


def simulate_projected_euler(z0, k, T=60.0, dt=1e-3):
    """
    Projected explicit Euler integration.
    Projection after each step prevents numerical drift outside lambda>=0, s>=0.
    """
    n_steps = int(T / dt)
    t = np.linspace(0.0, T, n_steps + 1)
    Z = np.zeros((n_steps + 1, 4), dtype=float)
    Z[0] = np.array(z0, dtype=float)

    for j in range(n_steps):
        dz = projected_rhs_regularized(Z[j], k)
        z_next = Z[j] + dt * dz

        z_next[2] = max(z_next[2], 0.0)  # lambda >= 0
        z_next[3] = max(z_next[3], 0.0)  # s >= 0

        Z[j + 1] = z_next

    return t, Z


# ----------------------------
# Gains and initial condition
# ----------------------------
gain_list = [0.25, 0.50, 2.00, 5.00]

# Chosen inside the negative-residual region for large gains
z0 = np.array([0.8, -0.5, 0.0, 0.0], dtype=float)


# ----------------------------
# Simulate
# ----------------------------
results = {}
for k in gain_list:
    t, Z = simulate_projected_euler(z0, k, T=60.0, dt=1e-3)
    results[k] = (t, Z)


# ----------------------------
# Print terminal states
# ----------------------------
print("Experiment 3: residual-square geometry and gain effects")
print("Problem: min 0.5||x-c||^2, g(x)=x1^2+x2-1 <= 0")
print("KKT: x*=(0,1), lambda*=1, s*=0")
print("Initial state:", z0)
print("-" * 110)
print(
    f"{'k':>7s} | {'||x-x*||':>11s} | {'|lambda-1|':>12s} | "
    f"{'|s|':>10s} | {'|r|':>10s} | {'min lambda_min(B)':>18s}"
)
print("-" * 110)

for k in gain_list:
    t, Z = results[k]
    zT = Z[-1]
    xT = zT[0:2]
    lamT = zT[2]
    sT = zT[3]
    rT = g_fun(xT) + sT

    b_vals = np.array([
        lambda_min_B(Z[j, 0:2], Z[j, 3], k)
        for j in range(len(t))
    ])

    print(
        f"{k:7.2f} | {np.linalg.norm(xT-x_star):11.3e} | "
        f"{abs(lamT-lambda_star):12.3e} | "
        f"{abs(sT):10.3e} | {abs(rT):10.3e} | "
        f"{np.min(b_vals):18.3e}"
    )


# ============================================================
# Figure
# ============================================================
plot_stride = 20

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.25, 5.25),
    facecolor="white"
)

ax1, ax2, ax3, ax4 = axes.ravel()

for ax in axes.ravel():
    ax.set_facecolor("white")
    ax.grid(True, linewidth=0.35, color="0.88")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


# ----------------------------
# Grid for curvature maps
# ----------------------------
x1_min, x1_max = -1.4, 1.4
x2_min, x2_max = -0.7, 1.5

x1_grid = np.linspace(x1_min, x1_max, 280)
x2_grid = np.linspace(x2_min, x2_max, 280)
X1, X2 = np.meshgrid(x1_grid, x2_grid)

G_grid = X1 ** 2 + X2 - 1.0

def curvature_grid(k):
    return np.minimum(1.0 + 2.0 * k * G_grid, 1.0)


levels = np.linspace(-6.0, 1.0, 50)
norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=1.0)
cmap = "RdBu_r"


def add_constraint_boundary(ax):
    boundary = 1.0 - x1_grid ** 2
    ax.plot(
        x1_grid,
        boundary,
        color="black",
        linestyle="--",
        linewidth=1.0
    )
    ax.text(
        -1.28,
        1.22,
        r"$g(x)=0$",
        fontsize=8.0,
        ha="left",
        va="center"
    )
    ax.plot(
        x_star[0],
        x_star[1],
        marker="*",
        markersize=9.5,
        color="black",
        zorder=8
    )


# ============================================================
# Panel (a): small-gain curvature map
# ============================================================
k_small = 0.25
B_small = curvature_grid(k_small)

im1 = ax1.contourf(
    X1, X2, B_small,
    levels=levels,
    cmap=cmap,
    norm=norm,
    extend="both"
)

if np.min(B_small) <= 0.0 <= np.max(B_small):
    ax1.contour(
        X1, X2, B_small,
        levels=[0.0],
        colors="black",
        linewidths=1.0
    )

add_constraint_boundary(ax1)

ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.set_title(r"(a) Curvature map, small gain $k=0.25$")
ax1.set_xlim(x1_min, x1_max)
ax1.set_ylim(x2_min, x2_max)


# ============================================================
# Panel (b): large-gain curvature map
# ============================================================
k_large = 2.00
B_large = curvature_grid(k_large)

im2 = ax2.contourf(
    X1, X2, B_large,
    levels=levels,
    cmap=cmap,
    norm=norm,
    extend="both"
)

if np.min(B_large) <= 0.0 <= np.max(B_large):
    ax2.contour(
        X1, X2, B_large,
        levels=[0.0],
        colors="black",
        linewidths=1.0
    )

add_constraint_boundary(ax2)

ax2.set_xlabel(r"$x_1$")
ax2.set_ylabel(r"$x_2$")
ax2.set_title(r"(b) Curvature map, large gain $k=2$")
ax2.set_xlim(x1_min, x1_max)
ax2.set_ylim(x2_min, x2_max)


# Shared colorbar for top row
cbar = fig.colorbar(
    im2,
    ax=[ax1, ax2],
    orientation="horizontal",
    fraction=0.055,
    pad=0.105,
    aspect=35
)
cbar.set_label(r"$\lambda_{\min} B(x,0)$")
cbar.ax.tick_params(labelsize=8.0)


# ============================================================
# Panel (c): x-plane trajectories for different gains
# ============================================================
boundary = 1.0 - x1_grid ** 2

ax3.plot(
    x1_grid,
    boundary,
    color="black",
    linestyle="--",
    linewidth=1.0
)

ax3.text(
    -1.30,
    1.22,
    r"$g(x)=0$",
    fontsize=8.0,
    ha="left",
    va="center"
)

for k in gain_list:
    t, Z = results[k]
    X = Z[::plot_stride, 0:2]

    ax3.plot(
        X[:, 0],
        X[:, 1],
        color=gain_colors[k],
        linewidth=1.45
    )

    ax3.plot(
        X[0, 0],
        X[0, 1],
        marker="x",
        markersize=5.6,
        markeredgewidth=1.3,
        color=gain_colors[k]
    )

    ax3.plot(
        X[-1, 0],
        X[-1, 1],
        marker="o",
        markersize=3.8,
        color=gain_colors[k]
    )

ax3.plot(
    x_star[0],
    x_star[1],
    marker="*",
    markersize=10,
    color="black",
    zorder=8
)

ax3.text(
    x_star[0] + 0.06,
    x_star[1] + 0.04,
    r"$x^\star$",
    fontsize=8.3
)

ax3.set_xlabel(r"$x_1$")
ax3.set_ylabel(r"$x_2$")
ax3.set_title(r"(c) Trajectories for different gains")
ax3.set_xlim(x1_min, x1_max)
ax3.set_ylim(x2_min, x2_max)


# ============================================================
# Panel (d): curvature along trajectories
# ============================================================
for k in gain_list:
    t, Z = results[k]
    tt = t[::plot_stride]

    b_vals = np.array([
        lambda_min_B(Z[j, 0:2], Z[j, 3], k)
        for j in range(0, len(t), plot_stride)
    ])

    ax4.plot(
        tt,
        b_vals,
        color=gain_colors[k],
        linewidth=1.35
    )

ax4.axhline(
    0.0,
    color="black",
    linestyle="--",
    linewidth=0.9
)

ax4.text(
    33.0,
    0.10,
    r"monotone certificate region",
    fontsize=8.0,
    ha="left",
    va="bottom"
)

ax4.text(
    33.0,
    -2.20,
    r"negative curvature region",
    fontsize=8.0,
    ha="left",
    va="center"
)

ax4.set_xlabel(r"Time $t$")
ax4.set_ylabel(r"$\lambda_{\min} B(x(t),s(t))$")
ax4.set_title(r"(d) Curvature along trajectories")
ax4.set_ylim(-6.2, 1.25)


# ============================================================
# Shared legend
# ============================================================
gain_handles = [
    Line2D(
        [0],
        [0],
        color=gain_colors[k],
        linewidth=1.6,
        label=rf"$k={k:g}$"
    )
    for k in gain_list
]

marker_handles = [
    Line2D(
        [0],
        [0],
        color="black",
        marker="x",
        linestyle="None",
        markersize=5.4,
        label=r"initial state"
    ),
    Line2D(
        [0],
        [0],
        color="black",
        marker="o",
        linestyle="None",
        markersize=4.0,
        label=r"terminal state"
    ),
    Line2D(
        [0],
        [0],
        color="black",
        marker="*",
        linestyle="None",
        markersize=8.0,
        label=r"KKT point"
    ),
]

fig.legend(
    handles=gain_handles + marker_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.005),
    ncol=7,
    frameon=False,
    fontsize=7.6,
    handlelength=2.2,
    columnspacing=1.1
)

fig.subplots_adjust(
    left=0.085,
    right=0.985,
    bottom=0.13,
    top=0.95,
    wspace=0.30,
    hspace=0.42
)

fig.savefig(
    os.path.join(OUT_DIR, "exp3_residual_square_geometry.pdf"),
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUT_DIR, "exp3_residual_square_geometry.png"),
    bbox_inches="tight",
    dpi=600
)

plt.show()

print("\nExperiment 3 figure saved to:", os.path.abspath(OUT_DIR))