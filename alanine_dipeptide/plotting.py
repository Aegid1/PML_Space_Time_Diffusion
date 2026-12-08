from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np

from visualization.utils import (
    COLORBAR_WIDTH,
    DOUBLE_COLUMN_WIDTH,
    ENERGY_CMAP,
    ENERGY_MAX,
    add_energy_colorbar,
    add_panel_headings,
    relative_free_energy,
    setup_plotting,
)


def ramachandran_histogram(samples, bins=60):
    """Return normalized bin masses on a common [-pi, pi)^2 angular grid."""
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    counts, phi_edges, psi_edges = np.histogram2d(samples[:, 0], samples[:, 1], bins=[edges, edges])
    return counts / counts.sum(), phi_edges, psi_edges


ALANINE_FIGURE_HEIGHT = 2.40


RAMACHANDRAN_REGIONS = {"C5": (-142.5, 157.5), "PII": (-76.5, 154.5), r"$\alpha_R$": (-76.5, -16.5), r"$\alpha_L$": (55.5, 28.5)}


def visualize_alanine_dipeptide(angles, conformer_images, representatives, bins=60):
    setup_plotting()
    angles = np.asarray(angles, dtype=float)
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, ALANINE_FIGURE_HEIGHT), layout="constrained")
    add_panel_headings(fig, ["A  Metastable states", "B  Ramachandran plot"])
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.08)
    structure_ax = fig.add_subplot(grid[0, 0])
    density_ax = fig.add_subplot(grid[0, 1])

    structure_ax.set_box_aspect(1)
    structure_ax.set_facecolor("white")
    structure_ax.set_axis_off()
    occupied = np.any(np.asarray(conformer_images)[..., :3] < 250, axis=(0, 3))
    rows, columns = np.nonzero(occupied)
    padding = max(2, round(0.02625 * occupied.shape[0]))
    common_crop = np.s_[max(0, rows.min() - padding):min(occupied.shape[0], rows.max() + padding + 1), max(0, columns.min() - padding):min(occupied.shape[1], columns.max() + padding + 1)]
    display_labels = {"C5": r"$C_5$", "PII": r"$P_{\mathrm{II}}$", r"$\alpha_R$": r"$\alpha_R$", r"$\alpha_L$": r"$\alpha_L$"}
    for index, (molecular_image, representative) in enumerate(zip(conformer_images, representatives)):
        tile = structure_ax.inset_axes([(index % 2) * 0.575, (0.5 if index < 2 else 0) - 0.02, 0.575, 0.5])
        tile.set_in_layout(False)
        tile.imshow(molecular_image[common_crop], interpolation="lanczos")
        tile.set_axis_off()
        tile.text(0.02, 0.90, display_labels[representative["label"]], transform=tile.transAxes, ha="left", va="top", fontsize=7)

    density, phi_edges, psi_edges = ramachandran_histogram(angles, bins=bins)
    free_energy = relative_free_energy(density)
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    image = density_ax.pcolormesh(phi_edges, psi_edges, free_energy.T, norm=norm, cmap=cmap, rasterized=True)
    create_angles(density_ax, label_y=True)
    
    for representative in representatives:
        label = representative["label"]
        center = np.deg2rad(representative["angles_degrees"])
        density_ax.add_patch(Circle(center, radius=np.deg2rad(15), facecolor="none", edgecolor="black" if label == r"$\alpha_L$" else "white", linestyle="--", linewidth=0.7, zorder=5))
        bin_indices = tuple(np.clip(np.searchsorted(edges, value, side="right") - 1, 0, bins - 1) for edges, value in zip((phi_edges, psi_edges), center))
        background = np.asarray(cmap(norm(free_energy[bin_indices])))[:3]
        label_color = "white" if label != r"$\alpha_L$" and background @ np.array([0.2126, 0.7152, 0.0722]) < 0.5 else "black"
        density_ax.text(*center, display_labels[label], ha="center", va="center", fontsize=7, color=label_color, zorder=6)
    
    add_energy_colorbar(fig, image, density_ax, extend="max")
    return fig


# Original Figure 4A: mueller_brown/mueller_brown_plotting.py:244-251, 291-309,
# 321-330. The exported size and outer edges are recorded in the report figure manifest.
_BOX_HEIGHT = 1.2532726692
_ROW_HEIGHT = 1.84
_BOX_BOTTOM = 0.26
_LEFT, _RIGHT = 0.4413888889, 5.22
_ROW_PADDING = 0.04


def create_panels(titles, heading, *, colorbars=()):
    setup_plotting()
    height = _BOX_HEIGHT
    row_height = _ROW_HEIGHT
    if colorbars == (1,):
        height = 1.85
        row_height = _BOX_BOTTOM + height + 0.32
        x_positions, width = (0.55, 2.85), height
    elif colorbars == (1, 2):
        x_positions, width = (_LEFT, 1.88, 3.55), _BOX_HEIGHT
    elif colorbars == (2,):
        x_positions, width = np.linspace(_LEFT, 3.55, 3), _BOX_HEIGHT
    else:
        gutter = 0.52
        width = (_RIGHT - _LEFT - (len(titles) - 1) * gutter) / len(titles)
        x_positions = [_LEFT + i * (width + gutter) for i in range(len(titles))]
    # Unlike Figure 4A, angular plots need square boxes and reserved colorbar gutters.
    # Position the boxes directly so fixed aspect and labels cannot push the row down.
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
    fig.text(0.01, (row_height - 0.03) / row_height, heading, ha="left", va="top", fontsize=8, fontweight="bold")
    axes = []
    for left, title in zip(x_positions, titles):
        bounds = [left / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, width / DOUBLE_COLUMN_WIDTH, height / row_height]
        ax = fig.add_axes(bounds)
        ax.set_title(title, fontsize=6, pad=2)
        axes.append(ax)
    return fig, axes


def create_colorbar(fig, mappable, ax, label, *, extend="neither", ticks=None):
    pos = ax.get_position(original=True)
    right = pos.x1 + 0.065 / DOUBLE_COLUMN_WIDTH
    cax = fig.add_axes([right, pos.y0, COLORBAR_WIDTH / DOUBLE_COLUMN_WIDTH, pos.height])
    if isinstance(ticks, MaxNLocator):
        lower, upper = mappable.get_clim()
        ticks = [value for value in ticks.tick_values(lower, upper) if lower <= value <= upper]
    bar = fig.colorbar(mappable, cax=cax, extend=extend, ticks=ticks, format="%g", extendfrac=0.05)
    cax.tick_params(length=2, pad=1)
    bar.set_label(label, labelpad=1.5)


def save_figure(fig, path):
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if bounds.x0 < -0.01 or bounds.x1 > DOUBLE_COLUMN_WIDTH + 0.01:
        raise ValueError(f"{path} has labels outside the standard figure width")
    # Follow report_ms2/regenerate_figures.py:156-158: crop vertically without rescaling the plots.
    # Pad both edges so adjacent rows have the reference 0.08-inch label-to-heading gap.
    bbox = Bbox.from_extents(0, bounds.y0 - _ROW_PADDING, DOUBLE_COLUMN_WIDTH, bounds.y1 + _ROW_PADDING)
    fig.savefig(path, bbox_inches=bbox, pad_inches=0)
    plt.close(fig)


def create_angles(ax, *, label_y):
    ticks = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
    ticklabels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), xlabel=r"$\varphi$", aspect="equal")
    ax.set_xticks(ticks, ticklabels)
    ax.set_yticks(ticks, ticklabels)
    if label_y:
        ax.set_ylabel(r"$\psi$")
    else:
        ax.tick_params(axis="y", labelleft=False)


def create_periodic_mesh(values, shape):
    return np.pad(np.asarray(values).reshape(shape).T, ((0, 1), (0, 1)), mode="wrap")


def plot_energy_fit(grid, fit, path):
    """Plot tabulated energy, fitted surrogate energy, and residual."""
    fig, axes = create_panels(["Tabulated energy", "Surrogate energy", "Fit residual"], "A  Energy fit", colorbars=(1, 2))
    phi = np.r_[grid.phi, grid.phi[0] + 2 * np.pi]
    psi = np.r_[grid.psi, grid.psi[0] + 2 * np.pi]
    norm = Normalize(vmin=float(grid.energies.min()), vmax=float(grid.energies.max()))
    contour_levels = np.linspace(float(grid.energies.min()), float(grid.energies.max()), 20)
    for ax, values in zip(axes[:2], (grid.energies, fit["prediction"])):
        mesh = create_periodic_mesh(values, grid.shape)
        # Match spacetime-geometry's visualize_energy / Figure 5 potential colormap and contours.
        energy = ax.pcolormesh(phi, psi, mesh, cmap="viridis", norm=norm, rasterized=True)
        ax.contour(phi, psi, mesh, levels=contour_levels, colors="k", linewidths=0.35, alpha=0.45)
    create_colorbar(fig, energy, axes[1], r"$U$", ticks=MaxNLocator(nbins=5))
    max_error = max(fit["max_abs_error"], 1e-8)
    error = axes[-1].pcolormesh(phi, psi, create_periodic_mesh(fit["residual"], grid.shape), cmap="coolwarm", vmin=-max_error, vmax=max_error, rasterized=True)
    create_colorbar(fig, error, axes[-1], r"$U_\theta-U$", ticks=MaxNLocator(nbins=5, symmetric=True))
    for index, ax in enumerate(axes):
        create_angles(ax, label_y=index == 0)
    save_figure(fig, path)


def plot_equilibrium(train, discard_rounds, path):
    """Plot Langevin basin-population convergence and Boltzmann discrepancy."""
    fig, axes = create_panels(["Cumulative basin populations", "Discrepancy from Boltzmann"], "B  Langevin equilibrium")
    for i, reference in enumerate(train["boltzmann_weights"]):
        steps = np.r_[0, train["langevin_steps"]]
        fractions = np.r_[train["initial_fractions"][i], train["cumulative_fractions"][:, i]]
        line, = axes[0].plot(steps, fractions, label=f"Basin {i + 1}")
        axes[0].axhline(reference, color=line.get_color(), linestyle="--")
    axes[0].legend(frameon=False, loc="best")
    initial_tv = 0.5 * (train["initial_fractions"] - train["boltzmann_weights"]).abs().sum()
    tv = np.r_[initial_tv, train["cumulative_total_variation"]]
    axes[1].plot(np.r_[0, train["langevin_steps"]], tv, label="Training (uniform)")
    if discard_rounds:
        axes[1].axvline(train["langevin_steps"][discard_rounds - 1], linestyle=":", c="0.35", label="End of burn-in")
    for ax in axes:
        ax.set_xlabel("Langevin steps per chain")
    axes[0].set_ylabel("Population")
    axes[1].set_ylabel("Total variation")
    axes[1].legend(frameon=False)
    save_figure(fig, path)


def plot_ramachandran_panels(datasets, titles, heading, path, *, bins=60):
    fig, axes = create_panels(titles, heading, colorbars=(len(titles) - 1,))
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    for index, (ax, samples) in enumerate(zip(axes, datasets)):
        density, phi, psi = ramachandran_histogram(samples, bins=bins)
        image = ax.pcolormesh(phi, psi, relative_free_energy(density).T, cmap=cmap, vmin=0, vmax=ENERGY_MAX, rasterized=True)
        create_angles(ax, label_y=index == 0)
    create_colorbar(fig, image, axes[-1], r"Energy / $k_BT$", extend="max", ticks=[0, 2, 4, 6, 8])
    save_figure(fig, path)


def plot_denoising_curves(ax, history):
    epochs = np.arange(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], label="Training")
    if history["validation"]:
        ax.plot(epochs, history["validation"], label="Held-out")
    ax.set(xlabel="Epoch", ylabel="Weighted denoising loss", yscale="log")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.5, 2.0, 3.0, 5.0)))
    ax.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
    ax.legend(frameon=False)


def plot_denoiser(train, generated, history, schedule, output):
    """Plot Ramachandran comparisons and denoiser training/schedule diagnostics."""
    output = Path(output)
    plot_ramachandran_panels((train, generated), ["Training", "VP diffusion"], "B  Ramachandran distributions", output / "alanine_ramachandran.pdf", bins=60)
    fig, axes = create_panels(["Denoising loss", "Adaptive log-SNR"], "A  Denoiser training")
    plot_denoising_curves(axes[0], history)
    edges = np.asarray(schedule["bin_edges"])
    axes[1].stairs(schedule["density"], edges, label="Learned proposal")
    axes[1].axhline(1 / (edges[-1] - edges[0]), color="0.35", linestyle="--", label="Uniform")
    axes[1].set(xlabel=r"Log-SNR $\lambda$", ylabel="Proposal density")
    axes[1].legend(frameon=False)
    save_figure(fig, output / "alanine_denoiser.pdf")
