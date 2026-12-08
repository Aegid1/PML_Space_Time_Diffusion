from pathlib import Path
import numpy as np
import torch
from matplotlib import pyplot as plt
from mueller_brown.mueller_brown_potential import mueller_brown_potential
from mueller_brown.mueller_brown_analysis import make_grid, minimum_energy_path, grid_to_points
from mueller_brown.mueller_brown_plotting import _add_mb_stationary_style, evaluate_on_grid
from pml_model.model import Model
from pml_model.vp import VP
from Milestone_2.geodesic import compute_geodesic, transition_path, denoise_spacetime_curve
import visualization.utils as vu
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import matplotlib.patheffects as pe
from simulation.langevin import load_trajectory
from AnalyticDenoiser import AnalyticDenoiser
from vp_linear import VPLogSNRLinear

X_RANGE = (-1.8, 1.1)
Y_RANGE = (-0.5, 2.0)

LOG_SNR_MIN = 4.0                # t_min via log SNR(t_min) = 4, as in the paper
MODEL_IS_SCORE_BASED = True      # True if the Milestone-1 model outputs the score instead of x0_hat
N_POINTS, N_ITER, NUM_NODES = 128, 1_000, 3
A = [-0.558, 1.442]              # upper left, deepest
B = [0.623, 0.028]               # lower right

PALETTE = vu.import_scientific_palette()
PATH_STYLE = {
    "straight": dict(color="white", lw=0.8, ls="--", label="Straight line"),
    "mep": dict(color="white", lw=1.0, ls="-", label="Minimum energy path"),
    "geodesic": dict(color="black", lw=1.2, ls="-", label="Geodesic"),
}
ENDPOINT_STYLE = dict(marker="o", ms=3.5, mfc="white", mec="black", mew=0.6, ls="none", zorder=6)
TOP_STYLE = dict(marker="^", ms=3.5, color="black", ls="none", zorder=5)
GEODESIC_CMAP = LinearSegmentedColormap.from_list("geodesic", [PALETTE[0], PALETTE[2], PALETTE[8]])  # along s
STRAIGHT_STYLE = dict(color="white", lw=0.9, ls="--", label="Straight line")
POTENTIAL_LEVELS = np.linspace(-160, 100, 18)
MEP_STYLE = dict(color="white", lw=1.1, label="MEP", zorder=5, path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])
TRANSITION_STYLE = dict(color=PALETTE[2], lw=0.4, alpha=0.6)


def max_energy_transition_path_points(transition_path_points):
    return float(torch.max(mueller_brown_potential(transition_path_points)))


def save(fig, path):
    """Save as PDF and PNG with the report settings from visualization.utils."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()   # resolve constrained layout, colorbar locator and heading alignment
    for suffix in vu.FORMATS:
        fig.savefig(path.with_suffix("." + suffix), dpi=vu.DPI, bbox_inches="tight", pad_inches=vu.PAD_INCHES)
    plt.close(fig)
    print(f"Saved {path.name}")


def draw_potential(ax, X, Y, potential, metadata):
    """Filled Müller–Brown potential with guide contours and stationary points; returns the mappable."""
    filled = ax.contourf(X.numpy(), Y.numpy(), potential, levels=POTENTIAL_LEVELS, cmap="viridis", extend="max")
    ax.contour(X.numpy(), Y.numpy(), np.minimum(potential, 100), levels=POTENTIAL_LEVELS, colors="k", linewidths=0.4, alpha=0.6)
    _add_mb_stationary_style(ax, torch.as_tensor(metadata["minima"], dtype=torch.float64).numpy(), torch.as_tensor(metadata["saddles"], dtype=torch.float64).numpy())
    ax.set(xlim=X_RANGE, ylim=Y_RANGE, xlabel="x", aspect="equal")
    return filled


def colored_path(ax, coords, **kwargs):
    """Line colored along the curve parameter s in [0, 1]; coords (N, 2) for 2D axes, (N, 3) for 3D axes."""
    coords = np.asarray(coords, dtype=float)
    segments = np.stack([coords[:-1], coords[1:]], axis=1)
    collection = Line3DCollection if coords.shape[1] == 3 else LineCollection
    lc = collection(segments, cmap=GEODESIC_CMAP, norm=Normalize(0, 1), capstyle="round", **kwargs)
    lc.set_array(np.linspace(0, 1, len(segments)))
    ax.add_collection(lc)
    return lc


def plot_geodesic_data_space(z, straight, mep, metadata, output):
    """Potential with stationary points, straight line, MEP and the geodesic projected onto data space."""
    X, Y = make_grid(X_RANGE, Y_RANGE, n=60)
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()

    fig = vu.new_figure(width=vu.SINGLE_COLUMN_WIDTH)
    ax = fig.add_subplot()
    filled = draw_potential(ax, X, Y, potential, metadata)
    ax.set_ylabel("y")

    ax.plot(*np.asarray(straight).T, **STRAIGHT_STYLE)
    ax.plot(*torch.as_tensor(mep).detach().cpu().numpy().T, **MEP_STYLE)
    colored_path(ax, z[:, :2], linewidths=1.4, zorder=6, path_effects=[pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    ax.plot([], [], color=PALETTE[2], lw=1.4, label="Geodesic")     # legend entry for the colored line
    ax.plot(z[[0, -1], 0], z[[0, -1], 1], **ENDPOINT_STYLE)

    ax.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", handlelength=1.4, fontsize=5, borderpad=0.3, labelspacing=0.2)
    bar = vu.add_energy_colorbar(fig, filled, ax, label=r"$U(x,y)$", extend="max")
    bar.set_ticks([-150, -100, -50, 0, 50, 100])
    # save(fig, output)
    plt.show()


def plot_transition_paths(straight, mep, paths, metadata, steps_per_point, output, max_paths=5):
    """A: straight line, B: minimum energy path, C: transition paths sampled along the geodesic.

    paths : np.ndarray, shape (n_paths, n_steps, 2), as returned by transition_path
    Panel C shows one state per geodesic point (every steps_per_point-th state) of the first max_paths paths.
    """
    X, Y = make_grid(X_RANGE, Y_RANGE, n=60)
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()
    straight = torch.as_tensor(straight, dtype=torch.float64)
    mep = torch.as_tensor(mep, dtype=torch.float64).detach().cpu()
    paths = np.asarray(paths)

    fig = vu.new_figure(height=0.72 * vu.FIGURE_HEIGHT)   # three equal-aspect panels need less height
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax in axes:
        filled = draw_potential(ax, X, Y, potential, metadata)
    axes[0].set_ylabel("y")

    axes[0].plot(*straight.numpy().T, **STRAIGHT_STYLE)
    axes[1].plot(*mep.numpy().T, **MEP_STYLE)
    # thicker, more opaque lines with a thin white outline, so the paths stand out from the contour lines
    path_style = {**TRANSITION_STYLE, "lw": 0.7, "alpha": 0.9, "zorder": 5,
                  "path_effects": [pe.Stroke(linewidth=1.3, foreground="white", alpha=0.6), pe.Normal()]}
    for path in paths[:max_paths]:
        axes[2].plot(*path[::steps_per_point].T, **path_style)

    # path_max = [max_energy_transition_path_points(torch.as_tensor(path, dtype=torch.float64)) for path in paths]

    bar = vu.add_energy_colorbar(fig, filled, axes.tolist(), label=r"$U(x,y)$", extend="max")
    bar.set_ticks([-150, -100, -50, 0, 50, 100])
    vu.add_panel_headings(fig, ["A  Straight line", "B  Minimum energy path", "C  Transition paths"])
    # save(fig, output)
    plt.show()


def plot_geodesic_spacetime(z, output):
    """Geodesic in spacetime (x, y, t) above the potential at t = 0."""
    X, Y = make_grid(X_RANGE, Y_RANGE, n=60)
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()

    fig = vu.new_figure(width=vu.SINGLE_COLUMN_WIDTH)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)   # draw the curve above the floor
    ax.contourf(X.numpy(), Y.numpy(), potential, levels=POTENTIAL_LEVELS, cmap="viridis", extend="max",
                zdir="z", offset=0, alpha=0.9, zorder=0)
    ax.plot(z[:, 0], z[:, 1], np.zeros(len(z)), color="white", lw=0.6, ls="--", zorder=1)   # shadow
    colored_path(ax, z, linewidths=1.6, zorder=2)
    ax.plot(z[[0, -1], 0], z[[0, -1], 1], z[[0, -1], 2], **ENDPOINT_STYLE)

    ax.set(xlim=X_RANGE, ylim=Y_RANGE, zlim=(0, 1.15 * z[:, 2].max()), xticks=[-1, 0, 1], yticks=[0, 1, 2])
    ax.zaxis.set_major_locator(plt.MaxNLocator(3))
    ax.set_xlabel("x", labelpad=-8)
    ax.set_ylabel("y", labelpad=-8)
    ax.set_zlabel(r"$t$", labelpad=-6)
    ax.tick_params(pad=-3, labelsize=5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(linewidth=0.3, color="0.85")
    ax.view_init(elev=20, azim=40)   # look across the A -> B direction
    ax.set_box_aspect((1, 1, 0.9), zoom=1.1)
    # save(fig, output)
    plt.show()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "mueller_brown"
    out_dir = root / "results"
    torch.manual_seed(0)

    vp = VP()
    model = Model(dim=2, hidden_dim=92, n_layers=3)
    model.load_state_dict(torch.load(data_dir / "model.pt", map_location="cpu", weights_only=True))
    _, config, _, _, _ = load_trajectory(data_dir / "traj0.h5") # contains the config on which the model was trained on

    # t_min = 0.001
    t_min = 0.038
    z_a, z_b = torch.tensor([*A, t_min], dtype=torch.float32), torch.tensor([*B, t_min], dtype=torch.float32)
    print(f"A = {A}, B = {B}, t_min = {t_min}")

    # z, energies = compute_geodesic(model, vp.noise_schedule, z_a, z_b, n_points=N_POINTS, n_iter=N_ITER, num_nodes=NUM_NODES, model_is_score_based=MODEL_IS_SCORE_BASED)
    # paths = transition_path(z, mueller_brown_potential, vp.noise_schedule, n_paths=10, steps_per_point=128, dt=4e-4, kT=config.kT)

    X,Y = make_grid(X_RANGE, Y_RANGE, n=60)
    points = grid_to_points(X, Y)

    # exponential noise schedule
    analytic_model = AnalyticDenoiser(config.kT, vp.noise_schedule, points)
    analytic_z, analytic_energies = compute_geodesic(analytic_model, vp.noise_schedule, z_a, z_b, n_points=N_POINTS, n_iter=N_ITER, num_nodes=NUM_NODES, model_is_score_based=False)
    analytic_paths = transition_path(analytic_z, mueller_brown_potential, vp.noise_schedule, n_paths=10, steps_per_point=128, dt=4e-4, kT=config.kT)

    # linear noise schedule
    # vp_linear = VPLogSNRLinear()
    # analytic_model_2 = AnalyticDenoiser(config.kT, vp_linear.noise_schedule, points)
    # analytic_z_2, analytic_energies_2 = compute_geodesic(analytic_model_2, vp_linear.noise_schedule, z_a, z_b, n_points=N_POINTS, n_iter=N_ITER, num_nodes=NUM_NODES, model_is_score_based=False)
    # analytic_paths_2 = transition_path(analytic_z_2, mueller_brown_potential, vp_linear.noise_schedule, n_paths=10, steps_per_point=128, dt=4e-4, kT=config.kT)

    straight = torch.as_tensor(np.linspace(A, B, N_POINTS), dtype=torch.float32)
    mep, stationary = minimum_energy_path()
    # plot_transition_paths(straight, mep, paths, stationary, N_POINTS, out_dir / "figures" / "transition_paths_mueller_brown")
    # analytic paths
    plot_transition_paths(straight, mep, analytic_paths, stationary, N_POINTS, out_dir / "figures" / "analytic_transition_paths_mueller_brown")
    # plot_transition_paths(straight, mep, analytic_paths_2, stationary, N_POINTS, out_dir / "figures" / "analytic_transition_paths_mueller_brown_different_noise_schedule")

    # i_top = int(np.argmax(z[:, 2]))
    i_top_analytic = int(np.argmax(analytic_z[:, 2]))
    # i_top_analytic_2 = int(np.argmax(analytic_z_2[:, 2]))
    # print(f"final energy          : {energies[-1]:.4f}")
    print(f"final energy analytic : {analytic_energies[-1]:.4f}")
    # print(f"final energy analytic : {analytic_energies_2[-1]:.4f}")
    # print(f"max t along geodesic  : {z[i_top, 2]:.3f} at s = {i_top / (N_POINTS - 1):.2f}, x = {z[i_top, :2]}")
    print(f"max t along analytic geodesic  : {analytic_z[i_top_analytic, 2]:.3f} at s = {i_top_analytic / (N_POINTS - 1):.2f}, x = {analytic_z[i_top_analytic, :2]}")
    print(f"max U straight line   : {max_energy_transition_path_points(straight):.2f}")
    print(f"max U MEP (barrier)   : {max_energy_transition_path_points(mep):.2f}")
    # print(f"max U geodesic x-proj : {max_energy_transition_path_points(z[:, :2]):.2f}")
    # print(f"max U analytic linear noise schedule geodesic x-proj : {max_energy_transition_path_points(analytic_z_2[:, :2]):.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # plot_geodesic_data_space(z, straight, mep, stationary, out_dir / "figures" / "geodesic_mueller_brown_data_space")
    analytic_x0 = denoise_spacetime_curve(analytic_model, analytic_z, vp.noise_schedule, False)
    plot_geodesic_data_space(analytic_x0, straight, mep, stationary, out_dir / "figures" / "analytic_geodesic_mueller_brown_data_space")
    # plot_geodesic_data_space(analytic_z_2, straight, mep, stationary, out_dir / "figures" / "analytic_geodesic_mueller_brown_data_space")

    # plot_geodesic_spacetime(z, out_dir / "figures" / "geodesic_mueller_brown_spacetime")
    plot_geodesic_spacetime(analytic_z, out_dir / "figures" / "geodesic_mueller_brown_spacetime") # exponential
    # plot_geodesic_spacetime(analytic_z_2, out_dir / "figures" / "geodesic_mueller_brown_spacetime") # linear