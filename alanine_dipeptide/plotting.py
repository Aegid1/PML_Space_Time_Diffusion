import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
import numpy as np

from visualization.utils import DOUBLE_COLUMN_WIDTH, ENERGY_CMAP, ENERGY_MAX, add_energy_colorbar, add_panel_headings, relative_free_energy, setup_plotting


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

    counts, phi_edges, psi_edges = np.histogram2d(angles[:, 0], angles[:, 1], bins=bins, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    area = (phi_edges[1] - phi_edges[0]) * (psi_edges[1] - psi_edges[0])
    density = counts / (counts.sum() * area)
    free_energy = relative_free_energy(density)
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    image = density_ax.pcolormesh(phi_edges, psi_edges, free_energy.T, norm=norm, cmap=cmap, rasterized=True)
    ticks = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    density_ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), xticks=ticks, yticks=ticks, xlabel=r"$\varphi$", ylabel=r"$\psi$", aspect="equal")
    density_ax.set_xticklabels(labels)
    density_ax.set_yticklabels(labels)
    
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
