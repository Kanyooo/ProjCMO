import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# ============================================================
# Experiment 2:
# Two-dimensional residual-regularized slack-lifted flow
#
# Problem:
#     min_x 0.5 ||x - c||^2
#     s.t.
#         g1(x) = x1 + x2 - 1 <= 0      active at optimum
#         g2(x) = x1 - 2 <= 0           inactive
#         g3(x) = x2 - 1 <= 0           inactive
#
# c = (1.5, 0.6)
#
# KKT point:
#     x*      = (0.95, 0.05)
#     lambda* = (0.55, 0, 0)
#     s*      = (0, 1.05, 0.95)
#
# Residual-regularized slack-lifted flow:
#     r          = Gx - q + s
#     dx/dt      = -(x-c) - G^T lambda - G^T Kpg r
#     dlambda/dt = Pi_T(lambda)(Kig r)
#     ds/dt      = Pi_T(s)(-lambda - Kpg r)
#
# Theory:
#     x(t) -> x*,
#     lambda(t) -> lambda*,
#     s(t) -> s*,
#     r(t) = Gx(t)-q+s(t) -> 0.
# ============================================================


# ----------------------------
# Output directory
# ----------------------------
OUT_DIR = "fig_exp2_2d_regularized_collapse"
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
# Colorblind-friendly palette
# Okabe--Ito colors
# ----------------------------
colors = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
]


# ----------------------------
# Problem data
# ----------------------------
c = np.array([1.5, 0.6], dtype=float)

# g(x) = Gx - q <= 0
G = np.array([
    [1.0, 1.0],  # x1 + x2 <= 1
    [1.0, 0.0],  # x1 <= 2
    [0.0, 1.0],  # x2 <= 1
], dtype=float)

q = np.array([1.0, 2.0, 1.0], dtype=float)

x_star = np.array([0.95, 0.05], dtype=float)
lambda_star = np.array([0.55, 0.0, 0.0], dtype=float)
s_star = q - G @ x_star

print("Canonical KKT point")
print("x*      =", x_star)
print("lambda* =", lambda_star)
print("s*      =", s_star)


# ----------------------------
# Regularization gains
# ----------------------------
# Kpg controls residual penalty in the primal/slack channels.
# Kig controls integral multiplier channel.
Kpg_diag = np.array([1.5, 1.5, 1.5], dtype=float)
Kig_diag = np.array([1.0, 1.0, 1.0], dtype=float)

Kpg = np.diag(Kpg_diag)
Kig = np.diag(Kig_diag)


# ----------------------------
# Projected dynamics
# ----------------------------
def projected_rhs_regularized(z):
    """
    z = [x1, x2, lambda1, lambda2, lambda3, s1, s2, s3]
    """
    x = z[0:2]
    lam = z[2:5]
    s = z[5:8]

    residual = G @ x - q + s

    # x-channel: negative gradient of augmented slack Lagrangian
    dx = -(x - c) - G.T @ lam - G.T @ (Kpg @ residual)

    # lambda-channel: projected multiplier dynamics
    lam_input = Kig @ residual
    dlam = np.empty_like(lam)
    for i in range(3):
        if lam[i] > 0.0:
            dlam[i] = lam_input[i]
        else:
            dlam[i] = max(lam_input[i], 0.0)

    # slack-channel: projected negative gradient in s
    s_input = -lam - Kpg @ residual
    ds = np.empty_like(s)
    for i in range(3):
        if s[i] > 0.0:
            ds[i] = s_input[i]
        else:
            ds[i] = max(s_input[i], 0.0)

    return np.concatenate([dx, dlam, ds])


def simulate_projected_euler(z0, T=60.0, dt=2e-3):
    """
    Projected explicit Euler integration.
    Projection after each step prevents numerical drift outside lambda>=0, s>=0.
    """
    n_steps = int(T / dt)
    t = np.linspace(0.0, T, n_steps + 1)
    Z = np.zeros((n_steps + 1, len(z0)), dtype=float)
    Z[0] = np.array(z0, dtype=float)

    for k in range(n_steps):
        dz = projected_rhs_regularized(Z[k])
        z_next = Z[k] + dt * dz

        # Enforce nonnegative cone constraints numerically
        z_next[2:5] = np.maximum(z_next[2:5], 0.0)
        z_next[5:8] = np.maximum(z_next[5:8], 0.0)

        Z[k + 1] = z_next

    return t, Z


# ----------------------------
# Initial conditions
# Same as Experiment 1 for direct comparison
# Each case: [x1, x2, lambda1, lambda2, lambda3, s1, s2, s3]
# ----------------------------
initial_conditions = [
    [ 2.3,  1.2, 0.00, 0.00, 0.00, 0.80, 0.10, 0.20],
    [-1.2,  2.3, 0.20, 0.00, 0.10, 0.20, 1.60, 0.40],
    [ 1.8, -1.5, 0.00, 0.40, 0.00, 1.20, 0.30, 1.80],
    [-1.5, -1.0, 0.10, 0.20, 0.20, 0.10, 2.00, 1.40],
    [ 0.2,  1.7, 0.60, 0.00, 0.00, 1.50, 0.70, 0.05],
]


# ----------------------------
# Simulate
# ----------------------------
results = []
for z0 in initial_conditions:
    t, Z = simulate_projected_euler(z0, T=60.0, dt=2e-3)
    results.append((z0, t, Z))


# ----------------------------
# Print terminal states
# ----------------------------
print("\nTerminal states for 2D Experiment 2")
print("Residual-regularized flow")
print("Kpg diag =", Kpg_diag)
print("Kig diag =", Kig_diag)
print("-" * 126)
print(
    f"{'case':>4s} | {'||x-x*||':>11s} | {'||lam-lam*||':>13s} | "
    f"{'||s-s*||':>11s} | {'||r||':>10s} | "
    f"{'s1(T)':>10s} | {'s2(T)':>10s} | {'s3(T)':>10s}"
)
print("-" * 126)

for idx, (z0, t, Z) in enumerate(results, start=1):
    zT = Z[-1]
    xT = zT[0:2]
    lamT = zT[2:5]
    sT = zT[5:8]
    rT = G @ xT - q + sT

    print(
        f"{idx:4d} | {np.linalg.norm(xT-x_star):11.3e} | "
        f"{np.linalg.norm(lamT-lambda_star):13.3e} | "
        f"{np.linalg.norm(sT-s_star):11.3e} | "
        f"{np.linalg.norm(rT):10.3e} | "
        f"{sT[0]:10.3e} | {sT[1]:10.3e} | {sT[2]:10.3e}"
    )


# ============================================================
# Clean combined 2x2 figure
# ============================================================
plot_stride = 10

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 5.2),
    facecolor="white"
)

ax1, ax2, ax3, ax4 = axes.ravel()

# Shared axis style
for ax in axes.ravel():
    ax.set_facecolor("white")
    ax.grid(True, linewidth=0.35, color="0.88")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


# ============================================================
# Panel (a): primal trajectories
# ============================================================
x1_grid = np.linspace(-1.8, 2.4, 300)
active_line = 1.0 - x1_grid

ax1.plot(
    x1_grid,
    active_line,
    color="black",
    linestyle="--",
    linewidth=1.0
)

ax1.text(
    -1.55,
    2.25,
    r"$x_1+x_2\leq 1$",
    fontsize=8.2,
    ha="left",
    va="center"
)

for idx, (z0, t, Z) in enumerate(results):
    X = Z[::plot_stride, 0:2]

    ax1.plot(
        X[:, 0],
        X[:, 1],
        color=colors[idx],
        linewidth=1.45
    )

    ax1.plot(
        X[0, 0],
        X[0, 1],
        marker="x",
        markersize=5.5,
        markeredgewidth=1.3,
        color=colors[idx]
    )

    ax1.plot(
        X[-1, 0],
        X[-1, 1],
        marker="o",
        markersize=3.8,
        color=colors[idx]
    )

ax1.plot(
    x_star[0],
    x_star[1],
    marker="*",
    markersize=10,
    color="black",
    zorder=8
)

ax1.text(
    x_star[0] + 0.06,
    x_star[1] + 0.06,
    r"$x^\star$",
    fontsize=8.3
)

ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.set_title(r"(a) Primal trajectories")
ax1.set_xlim(-1.8, 2.4)
ax1.set_ylim(-1.7, 2.5)
ax1.set_aspect("equal", adjustable="box")


# ============================================================
# Panel (b): full-state convergence error
# ============================================================
for idx, (z0, t, Z) in enumerate(results):
    tt = t[::plot_stride]
    X = Z[::plot_stride, 0:2]
    Lam = Z[::plot_stride, 2:5]
    S = Z[::plot_stride, 5:8]

    e_z = np.sqrt(
        np.sum((X - x_star[None, :]) ** 2, axis=1)
        +
        np.sum((Lam - lambda_star[None, :]) ** 2, axis=1)
        +
        np.sum((S - s_star[None, :]) ** 2, axis=1)
    )

    ax2.semilogy(
        tt,
        e_z + 1e-14,
        color=colors[idx],
        linewidth=1.35
    )

ax2.set_xlabel(r"Time $t$")
ax2.set_ylabel(r"$e_z(t)$")
ax2.set_title(r"(b) Full-state convergence")


# ============================================================
# Panel (c): residual norm ||Gx - q + s||
# ============================================================
for idx, (z0, t, Z) in enumerate(results):
    tt = t[::plot_stride]
    X = Z[::plot_stride, 0:2]
    S = Z[::plot_stride, 5:8]

    R = X @ G.T - q[None, :] + S
    r_norm = np.linalg.norm(R, axis=1)

    ax3.semilogy(
        tt,
        r_norm + 1e-14,
        color=colors[idx],
        linewidth=1.35
    )

ax3.set_xlabel(r"Time $t$")
ax3.set_ylabel(r"$\|Gx(t)-q+s(t)\|_2$")
ax3.set_title(r"(c) Residual consistency")


# ============================================================
# Panel (d): inactive slack trajectories in (s2, s3)
# ============================================================
# Reference unregularized zero-mode rectangle
rect = Rectangle(
    (0.0, 0.0),
    s_star[1],
    s_star[2],
    facecolor="#D9D4A8",
    edgecolor="black",
    linewidth=0.9,
    alpha=0.22,
    zorder=1
)

ax4.add_patch(rect)

# Canonical inactive slack point
ax4.plot(
    s_star[1],
    s_star[2],
    marker="*",
    markersize=10,
    color="black",
    zorder=8
)

ax4.text(
    s_star[1] - 0.16,
    s_star[2] + 0.05,
    r"$s^\star_{\mathcal{I}}$",
    fontsize=8.2,
    ha="left"
)

ax4.text(
    0.06,
    0.09,
    r"unregularized zero-mode face",
    fontsize=7.8,
    ha="left",
    va="bottom",
    color="0.30"
)

for idx, (z0, t, Z) in enumerate(results):
    S = Z[::plot_stride, 5:8]

    ax4.plot(
        S[:, 1],
        S[:, 2],
        color=colors[idx],
        linewidth=1.35
    )

    ax4.plot(
        S[0, 1],
        S[0, 2],
        marker="x",
        markersize=5.5,
        markeredgewidth=1.3,
        color=colors[idx]
    )

    ax4.plot(
        S[-1, 1],
        S[-1, 2],
        marker="o",
        markersize=3.8,
        color=colors[idx]
    )

ax4.set_xlabel(r"Inactive slack $s_2(t)$")
ax4.set_ylabel(r"Inactive slack $s_3(t)$")
ax4.set_title(r"(d) Collapse of zero-mode face")
ax4.set_xlim(-0.08, max(2.15, s_star[1] + 0.18))
ax4.set_ylim(-0.08, max(1.95, s_star[2] + 0.18))


# ============================================================
# Single shared legend: cases only
# ============================================================
case_handles = [
    Line2D(
        [0],
        [0],
        color=colors[idx],
        linewidth=1.6,
        label=rf"case {idx+1}"
    )
    for idx in range(len(initial_conditions))
]

fig.legend(
    handles=case_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.005),
    ncol=5,
    frameon=False,
    fontsize=7.8,
    handlelength=2.3,
    columnspacing=1.2
)

fig.subplots_adjust(
    left=0.085,
    right=0.985,
    bottom=0.12,
    top=0.95,
    wspace=0.30,
    hspace=0.34
)

fig.savefig(
    os.path.join(OUT_DIR, "exp2_2d_regularized_collapse_clean.pdf"),
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUT_DIR, "exp2_2d_regularized_collapse_clean.png"),
    bbox_inches="tight",
    dpi=600
)

plt.show()

print("\nClean combined figure saved to:", os.path.abspath(OUT_DIR))