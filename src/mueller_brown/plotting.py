"""Müller--Brown figures used in the report."""
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter
from plotting.style import DOUBLE_COLUMN_WIDTH, ENERGY_CMAP, ENERGY_MAX, FIGURE_HEIGHT, add_energy_colorbar, add_panel_headings, relative_free_energy
from mueller_brown.analysis import evaluate_on_grid, boltzmann_probabilities, grid_to_points
from mueller_brown.potential import MB_MINIMA, MB_STATE_NAMES, X_RANGE, Y_RANGE, mueller_brown_potential

MB_GRID_SIZE = 60
MB_ENERGY_TICKS = (0, 2, 4, 6, 8)


def add_potential_contours(ax, X, Y, levels=15, u_max=100.0):
    """Draws the contour lines of the Mueller-Brown potential (clipped at u_max) as reference."""
    u = evaluate_on_grid(mueller_brown_potential, X, Y).clamp(max=u_max)
    ax.contour(X.numpy(), Y.numpy(), u.numpy(), levels=levels, colors="k", linewidths=0.5, alpha=0.4)


def relative_potential_contours(X, Y, kT, levels=15, u_max=100.0):
    """Express the clean guide contours as fixed relative-energy levels."""
    u = evaluate_on_grid(mueller_brown_potential, X, Y).clamp(max=u_max).numpy()
    # Match the integer-level contour locator, then convert U to (U - U_min) / kT.
    potential_levels = MaxNLocator(levels + 1, min_n_ticks=1).tick_values(float(u.min()), float(u.max()))
    potential_levels = potential_levels[potential_levels > u.min()]
    return {
        "relative_levels": ((potential_levels - float(u.min())) / kT).tolist(),
        "linestyles": ["dashed" if level < 0 else "solid" for level in potential_levels],
    }


def compute_sample_density(samples, bins, x_range, y_range):
    counts, x_edges, y_edges = np.histogram2d(*samples.detach().cpu().numpy().T, bins=bins, range=[x_range, y_range])
    area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])
    return counts / (counts.sum() * area), x_edges, y_edges


def configure_energy_scale(samples, kT, bins=MB_GRID_SIZE, x_range=X_RANGE, y_range=Y_RANGE):
    """Recalibrate the MB cap so the analytical U=20 contour reaches darkest red."""
    global ENERGY_MAX
    density, x_edges, y_edges = compute_sample_density(samples, bins, x_range, y_range)
    x = torch.from_numpy(0.5 * (x_edges[1:] + x_edges[:-1])).double()
    y = torch.from_numpy(0.5 * (y_edges[1:] + y_edges[:-1])).double()
    grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
    u = mueller_brown_potential(grid_to_points(grid_x, grid_y)).numpy()
    area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])
    log_partition = float(np.log(np.exp(-u / kT).sum() * area))
    analytic_density = np.exp(-u / kT - log_partition)
    reference = float(max(density.max(), analytic_density.max()))
    ENERGY_MAX = float(20.0 / kT + log_partition + np.log(reference))


def visualize_mueller_brown_equilibrium(samples, X, Y, kT, bins=MB_GRID_SIZE, x_range=X_RANGE, y_range=Y_RANGE):
    """Show the MD and analytic Boltzmann relative free energies as a separate pair."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, FIGURE_HEIGHT), sharex=True, sharey=True, layout="constrained")
    add_panel_headings(fig, ["A  Boltzmann distribution", "B  MD samples"])
    density, x_edges, y_edges = compute_sample_density(samples, bins, x_range, y_range)
    x = torch.from_numpy(0.5 * (x_edges[1:] + x_edges[:-1])).double()
    y = torch.from_numpy(0.5 * (y_edges[1:] + y_edges[:-1])).double()
    grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
    area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])
    analytic_density = boltzmann_probabilities(grid_to_points(grid_x, grid_y), kT).reshape(density.shape).numpy() / area
    reference = max(density.max(), analytic_density.max())
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    for ax, values in zip(axes, [analytic_density, density]):
        img = ax.pcolormesh(x_edges, y_edges, relative_free_energy(values, reference).T, norm=norm, cmap=ENERGY_CMAP, rasterized=True)
        add_potential_contours(ax, X, Y)
        ax.set(xlabel="x", xlim=x_range, ylim=y_range, aspect="equal")
    axes[0].set_ylabel("y")
    add_energy_colorbar(fig, img, axes.tolist(), extend="max", ticks=MB_ENERGY_TICKS)
    return fig


def visualize_density_comparison(samples, generated, X, Y, bins=MB_GRID_SIZE, x_range=X_RANGE, y_range=Y_RANGE):
    """Compare the MD and diffusion sample densities."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, FIGURE_HEIGHT), sharex=True, sharey=True, layout="constrained")
    histograms = [compute_sample_density(values, bins, x_range, y_range) for values in (samples, generated)]
    reference = max(d.max() for d, _, _ in histograms)
    add_panel_headings(fig, ["A  MD samples", "B  Diffusion samples"])
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    for ax, (density, x_edges, y_edges) in zip(axes, histograms):
        img = ax.pcolormesh(x_edges, y_edges, relative_free_energy(density, reference).T, norm=norm, cmap=ENERGY_CMAP, rasterized=True)
        add_potential_contours(ax, X, Y)
        ax.set(xlabel="x", xlim=x_range, ylim=y_range, aspect="equal")
    axes[0].set_ylabel("y")
    add_energy_colorbar(fig, img, axes.tolist(), extend="max", ticks=MB_ENERGY_TICKS)
    return fig


def add_mb_stationary_style(ax, minima, saddles):
    """Use identical marker and annotation conventions on both Figure 1 panels."""
    points = np.vstack([minima, saddles])
    labels = [r"$\mathregular{A}$", r"$\mathregular{B}$", r"$\mathregular{C}$", r"$\mathregular{S}_{\mathregular{AC}}$", r"$\mathregular{S}_{\mathregular{CB}}$"]
    offsets = [(5, 7), (5, 7), (5, 8), (-6, -10), (-7, -11)]
    white_halo = [path_effects.Stroke(linewidth=1.5, foreground="white"), path_effects.Normal()]
    for index, (point, label, offset) in enumerate(zip(points, labels, offsets)):
        marker, size = ("o", 12) if index < len(minima) else ("s", 14)
        ax.scatter(*point, marker=marker, s=size, facecolors="white", edgecolors="black", linewidths=0.7, zorder=9)
        ax.annotate(label, xy=point, xytext=offset, textcoords="offset points", fontsize=6.5, fontweight="bold", color="black", ha="right" if offset[0] < 0 else "left", va="baseline", path_effects=white_halo, zorder=10)


def visualize_mueller_brown_minimum_energy_path(X, Y, path, metadata):
    """Place the saddle-connected minimum-energy route beside the potential energy surface."""
    potential = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()
    levels = np.linspace(-160, 100, 18)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, FIGURE_HEIGHT), sharex=True, sharey=True, layout="constrained")
    add_panel_headings(fig, ["A  Potential energy surface", "B  Minimum energy path"])
    for ax in axes:
        filled = ax.contourf(X.numpy(), Y.numpy(), potential, levels=levels, cmap="viridis", extend="max")
        ax.contour(X.numpy(), Y.numpy(), np.minimum(potential, 100), levels=levels, colors="k", linewidths=0.4, alpha=0.6)
        ax.set(xlabel="x", xlim=(float(X.min()), float(X.max())), ylim=(float(Y.min()), float(Y.max())), aspect="equal")
    axes[0].set_ylabel("y")
    minima = np.asarray(metadata["minima"], dtype=np.float64)
    saddles = np.asarray(metadata["saddles"], dtype=np.float64)
    bar = add_energy_colorbar(fig, filled, axes.tolist(), label=r"$U(x,y)$", extend="max")
    bar.set_ticks([-150, -100, -50, 0, 50, 100])

    values = path.detach().cpu().numpy()
    outline = [path_effects.Stroke(linewidth=2.0, foreground="black"), path_effects.Normal()]
    axes[1].plot(values[:, 0], values[:, 1], color="white", linewidth=1.1, path_effects=outline, zorder=5)
    for ax in axes:
        add_mb_stationary_style(ax, minima, saddles)
    return fig


def plot_running_state_fractions(ax, states, fractions, expected_state_fractions, first_step=0, save_every=1):
    """Plot cumulative state populations against simulation steps on ``ax``."""
    steps = first_step + np.arange(len(states)) * save_every
    for k, name in enumerate(MB_STATE_NAMES):
        color = f"C{[0, 4, 2][k]}"
        ax.plot(steps, fractions[:, k].numpy(), color=color, label=name)
        ax.axhline(expected_state_fractions[k].item(), color=color, ls="--")
    ax.set(ylim=(0, 1), xlim=(first_step, first_step + (len(states) - 1) * save_every))


def visualize_energy_landscapes(x, y, energies, timesteps, *, modes, figure, contour_levels, contour_linestyles, n_cols=5, clean_potential_grid=None):
    """Plot reference or learned energies across noise levels in a compact grid."""
    n_rows = int(np.ceil(len(timesteps) / n_cols))
    axes = np.atleast_1d(figure.subplots(n_rows, n_cols, sharex=True, sharey=True)).ravel()
    for index, (ax, energy, t) in enumerate(zip(axes, energies, timesteps.tolist())):
        energy = np.asarray(energy)
        energy = energy - np.nanmin(energy)
        img = ax.contourf(x, y, energy, levels=np.linspace(0, ENERGY_MAX, 51), cmap=ENERGY_CMAP, extend="max")
        # Rasterize the filled bands to avoid PDF stitching seams while keeping contours sharp.
        img.set_zorder(0)
        ax.set_rasterization_zorder(1)
        if t == 0.0 and clean_potential_grid is not None:
            add_potential_contours(ax, *clean_potential_grid)
        else:
            ax.contour(x, y, energy, levels=contour_levels, linestyles=contour_linestyles, colors="black", linewidths=0.5, alpha=0.4)
        for mode in modes[index]:
            ax.plot(mode["x"], mode["y"], "o", color="white", markeredgecolor="black", markersize=2.2, markeredgewidth=0.4)
        ax.set_title(rf"$t = {t:g}$", fontsize=6)
        ax.set(xticks=[-1, 0, 1], yticks=[0, 1, 2], xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal")
    for ax in axes[len(timesteps):]:
        ax.set_visible(False)
    for ax in axes[::n_cols]:
        ax.set_ylabel(r"$y$")
    for ax in axes[(n_rows - 1) * n_cols:]:
        ax.set_xlabel(r"$x$")
    add_energy_colorbar(figure, img, axes[:len(timesteps)].tolist(), extend="max", ticks=MB_ENERGY_TICKS)
    return figure


def visualize_md_sampling_diagnostics(samples, states, fractions, expected_state_fractions, first_step=0, save_every=1, x_range=X_RANGE, y_range=Y_RANGE):
    """Show nearest-minimum MD assignments and running populations in two stacked rows."""
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 2 * FIGURE_HEIGHT), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1), hspace=0)
    top.suptitle("A  Voronoi state assignment", x=0.01, ha="left", fontsize=8, fontweight="bold")
    bottom_heading = bottom.suptitle("B  Cumulative state populations", x=0.01, ha="left", fontsize=8, fontweight="bold")
    axes = top.subplots(1, len(MB_STATE_NAMES), sharey=True)
    ax = bottom.subplots()

    # Assign individual samples; histogram centers may cross Voronoi boundaries.
    points = samples.detach().cpu().numpy()
    labels = states.detach().cpu().numpy()
    minima = MB_MINIMA.detach().cpu().numpy().astype(float)
    segments = []
    for i in range(len(minima)):
        for j in range(i + 1, len(minima)):
            midpoint = (minima[i] + minima[j]) / 2
            delta = minima[j] - minima[i]
            direction = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            lower, upper = -np.inf, np.inf
            constraints = [(np.array([1., 0.]), x_range[1]), (np.array([-1., 0.]), -x_range[0]),
                           (np.array([0., 1.]), y_range[1]), (np.array([0., -1.]), -y_range[0])]
            # Clip each bisector to points where its pair is nearest; full bisectors would cross a third basin.
            for k in range(len(minima)):
                if k not in (i, j):
                    constraints.append((2 * (minima[k] - minima[i]), np.dot(minima[k], minima[k]) - np.dot(minima[i], minima[i])))
            for normal, bound in constraints:
                slope = np.dot(normal, direction)
                offset = bound - np.dot(normal, midpoint)
                if abs(slope) < 1e-12:
                    if offset < 0:
                        lower, upper = 1., 0.
                        break
                elif slope > 0:
                    upper = min(upper, offset / slope)
                else:
                    lower = max(lower, offset / slope)
            if lower < upper:
                segments.append(midpoint + np.array([lower, upper])[:, None] * direction)

    for k, (state_ax, name) in enumerate(zip(axes, MB_STATE_NAMES)):
        in_state = labels == k
        state_ax.scatter(points[~in_state, 0], points[~in_state, 1], s=1, color="lightgray", alpha=0.5, linewidths=0, rasterized=True)
        state_ax.scatter(points[in_state, 0], points[in_state, 1], s=1, color=f"C{[0, 4, 2][k]}", alpha=0.6, linewidths=0, rasterized=True)
        for segment in segments:
            state_ax.plot(segment[:, 0], segment[:, 1], color="black", ls="--", lw=0.6, alpha=0.7)
        state_ax.scatter(minima[k, 0], minima[k, 1], marker="x", color="black", s=18, zorder=5)
        state_ax.set_title(name, fontsize=6)
        state_ax.set(xlabel=r"$x$", xlim=x_range, ylim=y_range)
        state_ax.set_aspect("equal", anchor="N")
    axes[0].set_ylabel(r"$y$")
    plot_running_state_fractions(ax, states, fractions, expected_state_fractions, first_step=first_step, save_every=save_every)
    handles, legend_labels = ax.get_legend_handles_labels()
    legend = bottom.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.0, handletextpad=0.7, columnspacing=2.0, borderaxespad=1.25)
    for handle in legend.legend_handles:
        handle.set_linewidth(2)
    ax.set(xlabel="Simulation steps", ylabel="Population (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    # Transfer unused space below the fixed-aspect maps to the population axes.
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.04)
    fig.canvas.draw()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    row_gap = 2 * fig.get_layout_engine().get()["h_pad"]
    current_gap = (min(state_ax.xaxis.label.get_window_extent(renderer).y0 for state_ax in axes) - bottom_heading.get_window_extent(renderer).y1) / fig.dpi
    transfer = current_gap - row_gap
    row_heights = (top.bbox.height / fig.dpi - transfer, bottom.bbox.height / fig.dpi + transfer)
    top._subplotspec.get_gridspec().set_height_ratios(row_heights)
    fig.canvas.draw()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Match panel B's coordinate-box height to the maps and move its legend with the xlabel.
    box_height = axes[0].get_window_extent(renderer).height / fig.dpi
    bounds = ax.get_position()
    bottom_height = bottom.bbox.height / fig.dpi
    height_change = ax.get_window_extent(renderer).height / fig.dpi - box_height
    left = bottom.transSubfigure.inverted().transform(axes[0].get_window_extent(renderer).p0)[0]
    right = bottom.transSubfigure.inverted().transform(axes[-1].get_window_extent(renderer).p1)[0]
    ax.set_position([left, bounds.y1 - box_height / bottom_height, right - left, box_height / bottom_height])
    visible_ticks = [tick for tick in ax.xaxis.get_major_ticks() if ax.get_xlim()[0] <= tick.get_loc() <= ax.get_xlim()[1]]
    visible_ticks[-1].label1.set_horizontalalignment("right")
    legend.set_bbox_to_anchor((left, height_change / bottom_height, right - left, 1), transform=bottom.transSubfigure)
    legend.set_in_layout(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom_pad = fig.get_layout_engine().get()["h_pad"]
    crop_bottom = legend.get_window_extent(renderer).y0 / fig.dpi - bottom_pad
    fig._export_bbox_inches = (0, crop_bottom, DOUBLE_COLUMN_WIDTH, 2 * FIGURE_HEIGHT - crop_bottom)
    return fig

