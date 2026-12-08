"""Path styles and single-panel plots of geodesics and transition paths on Müller–Brown (Milestone 2)."""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import visualization.utils as vu
from mueller_brown.analysis import evaluate_on_grid, make_grid
from mueller_brown.plotting import add_mb_stationary_style
from mueller_brown.potential import X_RANGE, Y_RANGE, mueller_brown_potential

PALETTE = vu.import_scientific_palette()
GEODESIC_CMAP = LinearSegmentedColormap.from_list("geodesic", [PALETTE[0], PALETTE[2], PALETTE[8]])   # along s
POTENTIAL_LEVELS = np.linspace(-160, 100, 18)
HALO = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]
STRAIGHT_STYLE = dict(color="white", lw=0.9, ls="--", label="Straight line")
MEP_STYLE = dict(color="white", lw=1.1, label="MEP", zorder=5, path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])
ENDPOINT_STYLE = dict(marker="o", ms=3.5, mfc="white", mec="black", mew=0.6, ls="none", zorder=6)
TRANSITION_STYLE = dict(color=PALETTE[2], lw=0.7, alpha=0.9, zorder=5,
                        path_effects=[pe.Stroke(linewidth=1.3, foreground="white", alpha=0.6), pe.Normal()])
LEGEND_STYLE = dict(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", handlelength=1.4,
                    fontsize=5, borderpad=0.3, labelspacing=0.2)


def max_potential(points):
    """Highest Müller–Brown energy along a path (N, 2)."""
    return float(torch.max(mueller_brown_potential(torch.as_tensor(np.asarray(points), dtype=torch.float64))))


def draw_potential(ax, metadata, n=60):
    """Filled Müller–Brown potential with guide contours and stationary points; returns the mappable."""
    X, Y = make_grid(X_RANGE, Y_RANGE, n=n)
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()
    filled = ax.contourf(X.numpy(), Y.numpy(), potential, levels=POTENTIAL_LEVELS, cmap="viridis", extend="max")
    ax.contour(X.numpy(), Y.numpy(), np.minimum(potential, 100), levels=POTENTIAL_LEVELS, colors="k", linewidths=0.4, alpha=0.6)
    add_mb_stationary_style(ax, np.asarray(metadata["minima"], dtype=float), np.asarray(metadata["saddles"], dtype=float))
    ax.set(xlim=X_RANGE, ylim=Y_RANGE, xlabel="x", aspect="equal")
    return filled


def colored_path(ax, coords, **kwargs):
    """Line coloured along the curve parameter s in [0, 1]; coords (N, 2) for 2D axes, (N, 3) for 3D axes."""
    coords = np.asarray(coords, dtype=float)
    segments = np.stack([coords[:-1], coords[1:]], axis=1)
    collection = Line3DCollection if coords.shape[1] == 3 else LineCollection
    lc = collection(segments, cmap=GEODESIC_CMAP, norm=Normalize(0, 1), capstyle="round", **kwargs)
    lc.set_array(np.linspace(0, 1, len(segments)))
    ax.add_collection(lc)
    return lc


def _potential_colorbar(fig, filled, axes):
    bar = vu.add_energy_colorbar(fig, filled, axes, label=r"$U(x,y)$", extend="max")
    bar.set_ticks([-150, -100, -50, 0, 50, 100])


def plot_geodesic_data_space(xy, straight, mep, metadata, output):
    """Straight line, MEP and a curve in data space"""
    fig = vu.new_figure(width=vu.SINGLE_COLUMN_WIDTH)
    ax = fig.add_subplot()
    filled = draw_potential(ax, metadata)
    ax.set_ylabel("y")
    ax.plot(*np.asarray(straight).T, **STRAIGHT_STYLE)
    ax.plot(*np.asarray(mep).T, **MEP_STYLE)
    xy = np.asarray(xy)
    colored_path(ax, xy[:, :2], linewidths=1.4, zorder=6, path_effects=HALO)
    ax.plot([], [], color=PALETTE[2], lw=1.4, label="Geodesic")     # legend entry for the coloured line
    ax.plot(*xy[[0, -1], :2].T, **ENDPOINT_STYLE)
    ax.legend(**LEGEND_STYLE)
    _potential_colorbar(fig, filled, ax)
    vu.save(fig, output)


def plot_transition_paths(straight, mep, paths, metadata, steps_per_point, output, max_paths=5):
    """A: straight line, B: MEP, C: transition paths, one state per geodesic point of the first max_paths paths."""
    fig = vu.new_figure(height=0.72 * vu.FIGURE_HEIGHT)   # three equal-aspect panels need less height
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax in axes:
        filled = draw_potential(ax, metadata)
    axes[0].set_ylabel("y")
    axes[0].plot(*np.asarray(straight).T, **STRAIGHT_STYLE)
    axes[1].plot(*np.asarray(mep).T, **MEP_STYLE)
    for path in np.asarray(paths)[:max_paths]:
        axes[2].plot(*path[::steps_per_point].T, **TRANSITION_STYLE)
    _potential_colorbar(fig, filled, axes.tolist())
    vu.add_panel_headings(fig, ["A  Straight line", "B  Minimum energy path", "C  Transition paths"])
    vu.save(fig, output)


def plot_geodesic_spacetime(z, metadata, output):
    """Geodesic in spacetime (x, y, t) above the potential."""
    z = np.asarray(z)
    X, Y = make_grid(X_RANGE, Y_RANGE, n=60)
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()
    fig = vu.new_figure(width=vu.SINGLE_COLUMN_WIDTH)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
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
    ax.view_init(elev=20, azim=40)
    ax.set_box_aspect((1, 1, 0.9), zoom=1.1)
    vu.save(fig, output)
