import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# ============================================================
# Experiment 4:
# Nonunique multipliers do not remove inactive-slack zero modes
#
# Problem:
#     min_x 0.5 ||x - c||^2
#     s.t.
#         g1(x) = x1 + x2 - 1 <= 0          active
#         g2(x) = 2x1 + 2x2 - 2 <= 0        active, duplicate of g1
#         g3(x) = x1 - 2 <= 0               inactive
#         g4(x) = x2 - 1 <= 0               inactive
#
# c = (1.5, 0.6)
#
# KKT primal point:
#     x* = (0.95, 0.05)
#
# Multiplier set:
#     Lambda* = {lambda1 + 2 lambda2 = 0.55,
#                lambda1 >= 0, lambda2 >= 0,
#                lambda3 = lambda4 = 0}
#
# Canonical slack:
#     s* = (0, 0, 1.05, 0.95)
#
# Unregularized slack-lifted flow:
#     dx/dt      = -(x-c) - G^T lambda
#     dlambda/dt = Pi_T(lambda)(Gx - q + s)
#     ds/dt      = Pi_T(s)(-lambda)
#
# Theory:
#     x(t) -> x*
#     lambda(t) -> one point in Lambda*
#     s1(t), s2(t) -> 0
#     s3(t) -> sbar3 in [0, 1.05]
#     s4(t) -> sbar4 in [0, 0.95]
# ============================================================


# ----------------------------
# Output directory
# ----------------------------
OUT_DIR = "fig_exp4_nonunique_multiplier"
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
    [2.0, 2.0],  # 2x1 + 2x2 <= 2, duplicate active constraint
    [1.0, 0.0],  # x1 <= 2
    [0.0, 1.0],  # x2 <= 1
], dtype=float)

q = np.array([1.0, 2.0, 2.0, 1.0], dtype=float)

x_star = np.array([0.95, 0.05], dtype=float)
s_star = q - G @ x_star

# Active multiplier set:
# lambda1 + 2 lambda2 = beta, lambda1>=0, lambda2>=0
beta = 0.55
lambda_segment_start = np.array([beta, 0.0])
lambda_segment_end = np.array([0.0, beta / 2.0])

print("Experiment 4: Nonunique multipliers with inactive slack zero modes")
print("x* =", x_star)
print("s* =", s_star)
print("Multiplier set: lambda1 + 2 lambda2 = %.4f, lambda3=lambda4=0" % beta)


# ----------------------------
# Utility functions
# ----------------------------
def project_to_segment_2d(y, a, b):
    """
    Euclidean projection of y onto the line segment [a,b].
    """
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 0:
        return a.copy()
    tau = np.dot(y - a, ab) / denom
    tau = min(1.0, max(0.0, tau))
    return a + tau * ab


def distance_to_lambda_set(lam):
    """
    Distance from lambda=(lambda1,...,lambda4) to Lambda*.
    Lambda* is the active multiplier segment for (lambda1, lambda2),
    with lambda3=lambda4=0.
    """
    lam12 = lam[0:2]
    proj12 = project_to_segment_2d(lam12, lambda_segment_start, lambda_segment_end)
    return np.sqrt(np.sum((lam12 - proj12) ** 2) + lam[2] ** 2 + lam[3] ** 2)


def distance_to_slack_face(s):
    """
    Distance from s=(s1,...,s4) to the slack zero-mode face:
        s1=0, s2=0,
        s3 in [0,s3*],
        s4 in [0,s4*].
    """
    s_proj = s.copy()
    s_proj[0] = 0.0
    s_proj[1] = 0.0
    s_proj[2] = min(max(s[2], 0.0), s_star[2])
    s_proj[3] = min(max(s[3], 0.0), s_star[3])
    return np.linalg.norm(s - s_proj)


def distance_to_equilibrium_set(z):
    """
    Distance to product equilibrium set:
        x=x*,
        lambda in Lambda*,
        s in inactive slack zero-mode face.
    """
    x = z[0:2]
    lam = z[2:6]
    s = z[6:10]
    return np.sqrt(
        np.sum((x - x_star) ** 2)
        +
        distance_to_lambda_set(lam) ** 2
        +
        distance_to_slack_face(s) ** 2
    )


# ----------------------------
# Projected dynamics
# ----------------------------
def projected_rhs_unregularized(z):
    """
    z = [x1, x2, lambda1, lambda2, lambda3, lambda4, s1, s2, s3, s4]
    """
    x = z[0:2]
    lam = z[2:6]
    s = z[6:10]

    residual = G @ x - q + s

    dx = -(x - c) - G.T @ lam

    # lambda-channel projection
    dlam = np.empty_like(lam)
    for i in range(4):
        if lam[i] > 0.0:
            dlam[i] = residual[i]
        else:
            dlam[i] = max(residual[i], 0.0)

    # slack-channel projection
    ds = np.empty_like(s)
    for i in range(4):
        s_input = -lam[i]
        if s[i] > 0.0:
            ds[i] = s_input
        else:
            ds[i] = max(s_input, 0.0)

    return np.concatenate([dx, dlam, ds])


def simulate_projected_euler(z0, T=80.0, dt=2e-3):
    """
    Projected explicit Euler integration.
    Projection after each step prevents numerical drift outside lambda>=0, s>=0.
    """
    n_steps = int(T / dt)
    t = np.linspace(0.0, T, n_steps + 1)
    Z = np.zeros((n_steps + 1, len(z0)), dtype=float)
    Z[0] = np.array(z0, dtype=float)

    for k in range(n_steps):
        dz = projected_rhs_unregularized(Z[k])
        z_next = Z[k] + dt * dz

        # Enforce nonnegative cone constraints numerically
        z_next[2:6] = np.maximum(z_next[2:6], 0.0)
        z_next[6:10] = np.maximum(z_next[6:10], 0.0)

        Z[k + 1] = z_next

    return t, Z


# ----------------------------
# Initial conditions
# Each case:
# [x1, x2, lambda1, lambda2, lambda3, lambda4, s1, s2, s3, s4]
# ----------------------------
initial_conditions = [
    [ 2.3,  1.2, 0.00, 0.00, 0.00, 0.00, 0.80, 1.00, 0.10, 0.20],
    [-1.2,  2.3, 0.40, 0.00, 0.10, 0.00, 0.20, 0.30, 1.60, 0.40],
    [ 1.8, -1.5, 0.00, 0.50, 0.00, 0.20, 1.20, 1.50, 0.30, 1.80],
    [-1.5, -1.0, 0.10, 0.20, 0.20, 0.20, 0.10, 0.40, 2.00, 1.40],
    [ 0.2,  1.7, 0.80, 0.00, 0.00, 0.00, 1.40, 0.10, 0.70, 0.05],
]


# ----------------------------
# Simulate
# ----------------------------
results = []
for z0 in initial_conditions:
    t, Z = simulate_projected_euler(z0, T=80.0, dt=2e-3)
    results.append((z0, t, Z))


# ----------------------------
# Print terminal states
# ----------------------------
print("\nTerminal states for Experiment 4")
print("-" * 132)
print(
    f"{'case':>4s} | {'||x-x*||':>11s} | {'dist(lam,L*)':>13s} | "
    f"{'dist(s,S0)':>11s} | {'lambda1':>9s} | {'lambda2':>9s} | "
    f"{'s3(T)':>9s} | {'s4(T)':>9s} | {'dist(E0)':>10s}"
)
print("-" * 132)

for idx, (z0, t, Z) in enumerate(results, start=1):
    zT = Z[-1]
    xT = zT[0:2]
    lamT = zT[2:6]
    sT = zT[6:10]

    print(
        f"{idx:4d} | {np.linalg.norm(xT-x_star):11.3e} | "
        f"{distance_to_lambda_set(lamT):13.3e} | "
        f"{distance_to_slack_face(sT):11.3e} | "
        f"{lamT[0]:9.3e} | {lamT[1]:9.3e} | "
        f"{sT[2]:9.3e} | {sT[3]:9.3e} | "
        f"{distance_to_equilibrium_set(zT):10.3e}"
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
# Panel (b): active multiplier trajectories and KKT multiplier segment
# ============================================================
# KKT multiplier segment: lambda1 + 2 lambda2 = beta
seg_lam2 = np.linspace(0.0, beta / 2.0, 200)
seg_lam1 = beta - 2.0 * seg_lam2

ax2.plot(
    seg_lam1,
    seg_lam2,
    color="black",
    linewidth=2.0,
    solid_capstyle="round"
)

ax2.text(
    0.19,
    0.205,
    r"$\Lambda^\star$",
    fontsize=8.5,
    ha="left",
    va="center"
)

for idx, (z0, t, Z) in enumerate(results):
    Lam = Z[::plot_stride, 2:6]

    ax2.plot(
        Lam[:, 0],
        Lam[:, 1],
        color=colors[idx],
        linewidth=1.35
    )

    ax2.plot(
        Lam[0, 0],
        Lam[0, 1],
        marker="x",
        markersize=5.5,
        markeredgewidth=1.3,
        color=colors[idx]
    )

    ax2.plot(
        Lam[-1, 0],
        Lam[-1, 1],
        marker="o",
        markersize=3.8,
        color=colors[idx]
    )

ax2.set_xlabel(r"Active multiplier $\lambda_1(t)$")
ax2.set_ylabel(r"Active multiplier $\lambda_2(t)$")
ax2.set_title(r"(b) Nonunique multiplier limits")
ax2.set_xlim(-0.04, 0.70)
ax2.set_ylim(-0.03, 0.45)


# ============================================================
# Panel (c): distance to equilibrium set
# ============================================================
for idx, (z0, t, Z) in enumerate(results):
    tt = t[::plot_stride]

    e_set = np.array([
        distance_to_equilibrium_set(Z[j])
        for j in range(0, len(t), plot_stride)
    ])

    ax3.semilogy(
        tt,
        e_set + 1e-14,
        color=colors[idx],
        linewidth=1.35
    )

ax3.set_xlabel(r"Time $t$")
ax3.set_ylabel(r"$\operatorname{dist}(z(t),\mathcal{E}_0)$")
ax3.set_title(r"(c) Convergence to product equilibrium set")


# ============================================================
# Panel (d): terminal inactive slack face
# ============================================================
rect = Rectangle(
    (0.0, 0.0),
    s_star[2],
    s_star[3],
    facecolor="#D9D4A8",
    edgecolor="black",
    linewidth=0.9,
    alpha=0.28,
    zorder=1
)

ax4.add_patch(rect)

# Canonical inactive slack point
ax4.plot(
    s_star[2],
    s_star[3],
    marker="*",
    markersize=10,
    color="black",
    zorder=6
)

ax4.text(
    s_star[2] - 0.16,
    s_star[3] + 0.05,
    r"$s^\star_{\mathcal{I}}$",
    fontsize=8.2,
    ha="left"
)

for idx, (z0, t, Z) in enumerate(results):
    sT = Z[-1, 6:10]

    ax4.scatter(
        sT[2],
        sT[3],
        s=46,
        color=colors[idx],
        edgecolor="black",
        linewidth=0.4,
        zorder=5
    )

    ax4.text(
        sT[2] + 0.025,
        sT[3] + 0.025,
        rf"{idx+1}",
        fontsize=7.5,
        color=colors[idx]
    )

ax4.set_xlabel(r"Terminal inactive slack $\bar{s}_3$")
ax4.set_ylabel(r"Terminal inactive slack $\bar{s}_4$")
ax4.set_title(r"(d) Inactive slack zero-mode face")
ax4.set_xlim(-0.08, s_star[2] + 0.18)
ax4.set_ylim(-0.08, s_star[3] + 0.18)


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
    os.path.join(OUT_DIR, "exp4_nonunique_multiplier_zero_modes.pdf"),
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUT_DIR, "exp4_nonunique_multiplier_zero_modes.png"),
    bbox_inches="tight",
    dpi=600
)

plt.show()

print("\nExperiment 4 figure saved to:", os.path.abspath(OUT_DIR))