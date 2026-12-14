from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullLocator, PercentFormatter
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

VACUUM_STATE_CENTERS = {
    r"$C_{7\mathrm{eq}}$": np.array([-1.377, 1.094]),
    r"$C_5$": np.array([-2.577, 2.789]),
    r"$C_{7\mathrm{ax}}$": np.array([1.094, -0.882]),
}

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
    if colorbars == (0,):
        x_positions, widths = (_LEFT, 2.55, 4.10), [_BOX_HEIGHT, 1.12, 1.12]
    elif colorbars == (1,):
        height = 1.85
        row_height = _BOX_BOTTOM + height + 0.32
        x_positions, widths = (0.55, 2.85), [height, height]
    elif colorbars == (1, 2):
        x_positions, widths = (_LEFT, 1.88, 3.55), [_BOX_HEIGHT] * 3
    elif colorbars == (2,):
        x_positions, widths = np.linspace(_LEFT, 3.55, 3), [_BOX_HEIGHT] * 3
    else:
        if len(titles) == 3:
            width = _BOX_HEIGHT
            gutter = (_RIGHT - _LEFT - 3 * width) / 2
        else:
            gutter = 0.52
            width = (_RIGHT - _LEFT - (len(titles) - 1) * gutter) / len(titles)
        x_positions, widths = [_LEFT + i * (width + gutter) for i in range(len(titles))], [width] * len(titles)
    # Unlike Figure 4A, angular plots need square boxes and reserved colorbar gutters.
    # Position the boxes directly so fixed aspect and labels cannot push the row down.
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
    fig.text(0.01, (row_height - 0.03) / row_height, heading, ha="left", va="top", fontsize=8, fontweight="bold")
    axes = []
    for left, width, title in zip(x_positions, widths, titles):
        bounds = [left / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, width / DOUBLE_COLUMN_WIDTH, height / row_height]
        ax = fig.add_axes(bounds)
        ax.set_title(title, fontsize=7.5, pad=2.5)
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


def save_figure(fig, path, *, bottom_pad=_ROW_PADDING):
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if bounds.x0 < -0.01 or bounds.x1 > DOUBLE_COLUMN_WIDTH + 0.01:
        raise ValueError(f"{path} has labels outside the standard figure width")
    # Follow report_ms2/regenerate_figures.py:156-158: crop vertically without rescaling the plots.
    # Pad both edges so adjacent rows have the reference 0.08-inch label-to-heading gap.
    bbox = Bbox.from_extents(0, bounds.y0 - bottom_pad, DOUBLE_COLUMN_WIDTH, bounds.y1 + _ROW_PADDING)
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


def plot_metastable_states(
    conformer_images,
    labels,
    path,
    *,
    ramachandran_samples=None,
    states=None,
    bins=60,
    heading="A  Metastable states",
    ramachandran_title=r"Tabulated Boltzmann ($300\,\mathrm{K}$)",
):
    """Plot rendered all-atom conformers alone or paired beside a Ramachandran plot."""
    setup_plotting()
    n_states = len(conformer_images)

    if ramachandran_samples is None:
        pad = 4
        crops = []
        for image in conformer_images:
            img = np.asarray(image)
            occupied = np.any(img[..., :3] < 250, axis=-1)
            rows, columns = np.nonzero(occupied)
            crops.append(
                img[
                    max(0, rows.min() - pad):min(img.shape[0], rows.max() + pad + 1),
                    max(0, columns.min() - pad):min(img.shape[1], columns.max() + pad + 1),
                ]
            )
        row_height = 1.20
        bottom_y = 0.02
        avail_h = 0.88
        max_h = max(crop.shape[0] for crop in crops)
        scale = avail_h / max_h
        widths = [crop.shape[1] * scale for crop in crops]
        heights = [crop.shape[0] * scale for crop in crops]
        x_left = 0.24
        x_right = 4.88
        gap = (x_right - x_left - sum(widths)) / max(1, n_states - 1)
        y_mid = bottom_y + 0.5 * avail_h
        label_y = (bottom_y + avail_h + 0.02) / row_height

        fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
        fig.text(0.01, (row_height - 0.03) / row_height, heading, ha="left", va="top", fontsize=8, fontweight="bold")
        x_cur = x_left
        for crop, label, width_in, height_in in zip(crops, labels, widths, heights):
            ax = fig.add_axes([x_cur / DOUBLE_COLUMN_WIDTH, (y_mid - 0.5 * height_in) / row_height, width_in / DOUBLE_COLUMN_WIDTH, height_in / row_height])
            ax.imshow(crop, interpolation="lanczos")
            ax.set_axis_off()
            fig.text(x_cur / DOUBLE_COLUMN_WIDTH, label_y, label, ha="left", va="top", fontsize=7)
            x_cur += width_in + gap
        save_figure(fig, path, bottom_pad=_ROW_PADDING + 0.165)
        return

    occupied = np.any(np.asarray(conformer_images)[..., :3] < 250, axis=(0, 3))
    rows, columns = np.nonzero(occupied)
    padding = max(2, round(0.03 * occupied.shape[0]))
    common_crop = np.s_[
        max(0, rows.min() - padding):min(occupied.shape[0], rows.max() + padding + 1),
        max(0, columns.min() - padding):min(occupied.shape[1], columns.max() + padding + 1),
    ]

    box_height = 1.95
    row_height = _BOX_BOTTOM + box_height + 0.30
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
    fig.text(0.01, (row_height - 0.03) / row_height, heading, ha="left", va="top", fontsize=8, fontweight="bold")

    # Left 1/3 column: stack the 3D conformers vertically with labels to their left.
    tile_h = box_height / n_states
    for index, (image, label) in enumerate(zip(conformer_images, labels)):
        y0 = (_BOX_BOTTOM + box_height - (index + 1) * tile_h) / row_height
        height = tile_h / row_height
        ax = fig.add_axes([0.28 / DOUBLE_COLUMN_WIDTH, y0, 1.45 / DOUBLE_COLUMN_WIDTH, height])
        ax.imshow(image[common_crop], interpolation="lanczos")
        ax.set_axis_off()
        fig.text(0.05 / DOUBLE_COLUMN_WIDTH, y0 + 0.5 * height, label, ha="left", va="center", fontsize=6.5)

    # Right 2/3 region: square Ramachandran density plot with dashed state circles.
    ax = fig.add_axes([2.45 / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, box_height / DOUBLE_COLUMN_WIDTH, box_height / row_height])
    ax.set_title(ramachandran_title, fontsize=7.5, pad=2.5)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    density, phi_edges, psi_edges = ramachandran_histogram(ramachandran_samples, bins=bins)
    free_energy = relative_free_energy(density)
    image = ax.pcolormesh(phi_edges, psi_edges, free_energy.T, cmap=cmap, norm=norm, rasterized=True)
    create_angles(ax, label_y=True)
    create_colorbar(fig, image, ax, r"Energy / $k_BT$", extend="max", ticks=[0, 2, 4, 6, 8])
    if states is not None:
        radius = np.deg2rad(20.5)
        for label, (phi_c, psi_c) in states:
            bin_indices = tuple(np.clip(np.searchsorted(edges, val, side="right") - 1, 0, bins - 1) for edges, val in zip((phi_edges, psi_edges), (phi_c, psi_c)))
            bg = np.asarray(cmap(norm(free_energy[bin_indices])))[:3]
            color = "white" if bg @ np.array([0.2126, 0.7152, 0.0722]) < 0.5 else "black"
            ax.add_patch(Circle((phi_c, psi_c), radius=radius, facecolor="none", edgecolor=color, linestyle="--", linewidth=0.7, zorder=5))
            ax.text(phi_c, psi_c, label, ha="center", va="center", fontsize=5.8, color=color, zorder=6)
    save_figure(fig, path)


def _align_outer_xticklabels(ax):
    """Align outermost x-axis tick labels flush with the axes spines."""
    xticklabels = ax.get_xticklabels()
    xticklabels[0].set_horizontalalignment("left")
    xticklabels[-1].set_horizontalalignment("right")


def plot_ramachandran_and_energy_fit(
    ramachandran_samples,
    grid,
    fit,
    path,
    *,
    states=None,
    bins=60,
    left_heading="B  Ramachandran plot",
    right_heading="C  Energy surrogate model",
    energy_label=r"$U\ [\mathrm{kJ\,mol}^{-1}]$",
):
    """Plot the Boltzmann Ramachandran distribution beside Reference/Prediction energy surfaces."""
    setup_plotting()
    box = _BOX_HEIGHT
    row_height = _BOX_BOTTOM + box + 0.34
    cbar_w = 0.055
    x_b, cbar1_x, x_c1, x_c2, cbar2_x = 0.44, 1.735, 2.22, 3.63, 4.925

    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
    heading_y = (row_height - 0.03) / row_height
    fig.text(0.01, heading_y, left_heading, ha="left", va="top", fontsize=8, fontweight="bold")

    # Panel B: Ramachandran distribution with no subplot title
    ax_b = fig.add_axes([x_b / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, box / DOUBLE_COLUMN_WIDTH, box / row_height])
    cmap_ram = plt.colormaps[ENERGY_CMAP].copy()
    cmap_ram.set_bad("white")
    norm_ram = Normalize(vmin=0, vmax=ENERGY_MAX)
    density, phi_edges, psi_edges = ramachandran_histogram(ramachandran_samples, bins=bins)
    free_energy = relative_free_energy(density)
    image_b = ax_b.pcolormesh(phi_edges, psi_edges, free_energy.T, cmap=cmap_ram, norm=norm_ram, rasterized=True)
    create_angles(ax_b, label_y=True)
    ax_b.set_ylabel(r"$\psi$", labelpad=1.0)
    if states is not None:
        radius = np.deg2rad(17.0)
        for label, (phi_c, psi_c) in states:
            ax_b.add_patch(
                Circle(
                    (phi_c, psi_c),
                    radius=radius,
                    facecolor="none",
                    edgecolor="black",
                    linestyle=(0, (3.0, 1.5)),
                    linewidth=0.80,
                    zorder=5,
                )
            )
            label_x = phi_c + radius + 0.14
            label_y = min(psi_c, np.pi - 0.42)
            ax_b.text(label_x, label_y, label, ha="left", va="center", fontsize=6.0, color="black", zorder=6)

    cax1 = fig.add_axes([cbar1_x / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / row_height])
    bar1 = fig.colorbar(image_b, cax=cax1, extend="max", ticks=[0, 2, 4, 6, 8], format="%g", extendfrac=0.05)
    cax1.tick_params(length=2, pad=1)
    bar1.set_label(r"Energy / $k_BT$", labelpad=1.0)

    # Panel C: Reference and Prediction energy surfaces
    phi = np.r_[grid.phi, grid.phi[0] + 2 * np.pi]
    psi = np.r_[grid.psi, grid.psi[0] + 2 * np.pi]
    vmin, vmax = float(grid.energies.min()), float(grid.energies.max())
    norm_e = Normalize(vmin=vmin, vmax=vmax)
    contour_levels = np.linspace(vmin, vmax, 20)

    axes_c = []
    mappable_c = None
    for idx, (xc, title, values) in enumerate(zip((x_c1, x_c2), ("Reference", "Prediction"), (grid.energies, fit["prediction"]))):
        ax_c = fig.add_axes([xc / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, box / DOUBLE_COLUMN_WIDTH, box / row_height])
        ax_c.set_title(title, fontsize=7.5, pad=2.5)
        mesh = create_periodic_mesh(values, grid.shape)
        mappable_c = ax_c.pcolormesh(phi, psi, mesh, cmap="viridis", norm=norm_e, rasterized=True)
        ax_c.contour(phi, psi, mesh, levels=contour_levels, colors="k", linewidths=0.35, alpha=0.45)
        create_angles(ax_c, label_y=False)
        axes_c.append(ax_c)

    lower, upper = mappable_c.get_clim()
    ticks_c = [value for value in MaxNLocator(nbins=5).tick_values(lower, upper) if lower <= value <= upper]
    cax2 = fig.add_axes([cbar2_x / DOUBLE_COLUMN_WIDTH, _BOX_BOTTOM / row_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / row_height])
    bar2 = fig.colorbar(mappable_c, cax=cax2, ticks=ticks_c, format="%g")
    cax2.tick_params(length=2, pad=1)
    bar2.set_label(energy_label, labelpad=1.0)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    c_left = min(
        axes_c[0].get_window_extent(renderer).x0,
        axes_c[0].get_xticklabels()[0].get_window_extent(renderer).x0,
    ) / (fig.dpi * DOUBLE_COLUMN_WIDTH)
    fig.text(c_left, heading_y, right_heading, ha="left", va="top", fontsize=8, fontweight="bold")

    save_figure(fig, path)


def _canonical_basin_color(name, fallback_index, cycle):
    canonical = {r"$C_5$": 0, r"$C_{7\mathrm{eq}}$": 1, r"$C_{7\mathrm{ax}}$": 2}
    return cycle[canonical.get(name, fallback_index) % len(cycle)]


def plot_equilibrium_three_setups(rows_spec, path, *, bins=60):
    """Plot a 3-row x 3-column comparison: [Reference | MD Simulation | Cumulative populations] per setup."""
    setup_plotting()
    box = _BOX_HEIGHT
    total_height = 6.08
    row_bottoms = [4.44, 2.46, 0.48]
    col1_x, col2_x, cbar_x, cbar_w, col3_x, col3_w = 0.44, 1.92, 3.22, 0.055, 3.97, box

    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, total_height))
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    legend_handles = {}
    for row_idx, (y0, spec) in enumerate(zip(row_bottoms, rows_spec)):
        heading_y = (y0 + box + 0.31) / total_height
        fig.text(
            0.01,
            heading_y,
            spec["heading"],
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
        )

        image = None
        for col_idx, (cx, ctitle, samples) in enumerate(
            zip([col1_x, col2_x], ["Reference", "MD simulation"], [spec["tab_samples"], spec["sim_samples"]])
        ):
            ax = fig.add_axes([cx / DOUBLE_COLUMN_WIDTH, y0 / total_height, box / DOUBLE_COLUMN_WIDTH, box / total_height])
            ax.set_title(ctitle, fontsize=7.5, pad=2.5)
            density, phi_edges, psi_edges = ramachandran_histogram(samples, bins=bins)
            image = ax.pcolormesh(phi_edges, psi_edges, relative_free_energy(density).T, cmap=cmap, norm=norm, rasterized=True)
            create_angles(ax, label_y=(col_idx == 0))
            ax.set_xlabel(r"$\varphi$", labelpad=1.5)

        cax = fig.add_axes([cbar_x / DOUBLE_COLUMN_WIDTH, y0 / total_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / total_height])
        bar = fig.colorbar(image, cax=cax, extend="max", ticks=[0, 2, 4, 6, 8], format="%g", extendfrac=0.05)
        cax.tick_params(length=2, pad=1)
        bar.set_label(r"Energy / $k_BT$", labelpad=1.0)

        ax_pop = fig.add_axes([col3_x / DOUBLE_COLUMN_WIDTH, y0 / total_height, col3_w / DOUBLE_COLUMN_WIDTH, box / total_height])
        ax_pop.set_title("Cumulative basin populations", fontsize=7.5, pad=2.5)
        eq = spec["eq"]
        names = spec["names"]
        burn_in = spec.get("burn_in", 0)
        show_burn_in = spec.get("show_burn_in", False)
        include_initial = spec.get("include_initial", False)
        frac_key = "round_fractions" if spec.get("use_round_fractions", False) else "cumulative_fractions"
        steps = np.asarray(eq["langevin_steps"]) if show_burn_in else np.asarray(eq["langevin_steps"]) - burn_in
        if include_initial:
            steps = np.r_[0, steps]
        if show_burn_in:
            ax_pop.axvspan(0.0, float(burn_in), color="0.93", zorder=0)
            ax_pop.axvline(float(burn_in), color="0.45", linestyle=":", linewidth=0.75, zorder=2)
            ax_pop.text(0.5 * float(burn_in), 0.695, "Burn-in", ha="center", va="top", fontsize=5.0, color="0.35", zorder=4)
            burn_in_steps = np.asarray(spec["burn_in_steps"])
            burn_in_fracs = np.asarray(spec["burn_in_fractions"])
        for i, (ref, name) in enumerate(zip(eq["boltzmann_weights"], names)):
            color = _canonical_basin_color(name, i, cycle)
            fracs = np.asarray(eq[frac_key][:, i])
            if include_initial:
                fracs = np.r_[eq["initial_fractions"][i], fracs]
            if show_burn_in:
                ax_pop.plot(burn_in_steps, burn_in_fracs[:, i], color=color, alpha=0.55, linewidth=0.75, zorder=2.5)
            line, = ax_pop.plot(steps, fracs, color=color, label=name, zorder=3)
            ax_pop.axhline(float(ref), color=color, linestyle="--")
            if row_idx == len(rows_spec) - 1:
                legend_handles[name] = line

        ax_pop.set(ylim=(-0.03, 0.72), xlim=(0.0, float(steps[-1])))
        ax_pop.set_ylabel("Population [%]", labelpad=3.0)
        ax_pop.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax_pop.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
        end_step = float(steps[-1])
        if end_step <= 1200:
            ax_pop.set_xticks([0, 200, 400, 600, 800, 1000])
        elif end_step <= 6000:
            ax_pop.set_xticks([0, 2500, 5000])
        elif end_step >= 15500:
            ax_pop.set_xticks([0, 4000, 8000, 12000, 16000])
        elif end_step >= 14500:
            ax_pop.set_xticks([0, 5000, 10000, 15000])
        elif end_step >= 12000:
            ax_pop.set_xticks([0, 3200, 6400, 9600, 12800])
        else:
            ax_pop.set_xticks([0, 2500, 5000, 7500, 10000])
        _align_outer_xticklabels(ax_pop)
        if spec.get("xlabel"):
            ax_pop.set_xlabel(spec["xlabel"], labelpad=1.5)

    ordered_names = [n for n in (r"$C_5$", r"$C_{7\mathrm{eq}}$", r"$C_{7\mathrm{ax}}$") if n in legend_handles]
    if not ordered_names:
        ordered_names = list(legend_handles.keys())
    legend = fig.legend(
        [legend_handles[n] for n in ordered_names],
        ordered_names,
        loc="lower center",
        bbox_to_anchor=((col3_x + 0.5 * col3_w) / DOUBLE_COLUMN_WIDTH, 0.0),
        ncol=3,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    for handle in legend.legend_handles:
        handle.set_linewidth(1.5)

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


def plot_denoiser_comparison(
    train,
    generated_baseline,
    generated_edm,
    baseline_history,
    baseline_schedule,
    edm_history,
    output,
    *,
    bins=60,
):
    """Plot Figure 3A (Ramachandran comparison) and Figure 3B/C (Baseline vs EDM training)."""
    setup_plotting()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    fig3a, axes3a = create_panels(
        ["Training data", "Baseline (Karczewski et al., 2026)", "EDM (Ours)"],
        "A  Ramachandran plots",
        colorbars=(2,),
    )
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    image = None
    for idx, (ax, samples) in enumerate(zip(axes3a, (train, generated_baseline, generated_edm))):
        density, phi_edges, psi_edges = ramachandran_histogram(samples, bins=bins)
        image = ax.pcolormesh(phi_edges, psi_edges, relative_free_energy(density).T, cmap=cmap, norm=norm, rasterized=True)
        create_angles(ax, label_y=(idx == 0))
    create_colorbar(fig3a, image, axes3a[-1], r"Energy / $k_BT$", extend="max", ticks=[0, 2, 4, 6, 8])
    save_figure(fig3a, output / "alanine_ramachandran.pdf")

    fig3bc, (ax_b1, ax_b2, ax_c) = create_panels(
        ["Training loss", "Log-SNR proposal", "Training loss"],
        "B  Baseline training (Karczewski et al., 2026)",
    )
    heading_y = (_ROW_HEIGHT - 0.03) / _ROW_HEIGHT

    plot_denoising_curves(ax_b1, baseline_history)
    ax_b1.set_ylabel("Loss [arb. units]")
    if ax_b1.get_legend() is not None:
        ax_b1.get_legend().remove()

    edges = np.asarray(baseline_schedule["bin_edges"])
    stairs_artist = ax_b2.stairs(baseline_schedule["density"], edges, linewidth=plt.rcParams["lines.linewidth"], label="Proposal")
    ax_b2.axhline(1.0 / (edges[-1] - edges[0]), color="0.35", linestyle="--", label="Uniform")
    ax_b2.set(xlabel=r"Log-SNR $\lambda$", ylabel=r"$q(\lambda)$", xlim=(float(edges[0]), float(edges[-1])))
    ax_b2.set_ylim(bottom=0.0)
    ax_b2.set_xticks([-12, -6, 0, 6, 12])
    _align_outer_xticklabels(ax_b2)
    ax_b2.legend(
        [
            Line2D([], [], color=stairs_artist.get_edgecolor(), linewidth=1.5),
            Line2D([], [], color="0.35", linestyle="--", dashes=(2.4, 1.6), linewidth=1.5),
        ],
        ["Proposal", "Uniform"],
        loc="upper right",
        frameon=False,
        fontsize=6.0,
        handlelength=1.6,
        handletextpad=0.5,
    )

    epochs = np.arange(1, len(edm_history["train"]) + 1)
    ax_c.plot(epochs, edm_history["train"])
    ax_c.set(xlabel="Epoch", ylabel="Loss [arb. units]", yscale="log")
    ax_c.yaxis.set_major_locator(LogLocator(base=10, subs=np.arange(1.0, 2.0, 0.1)))
    ax_c.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_c.yaxis.set_minor_locator(NullLocator())
    if len(epochs) >= 200:
        for ax in (ax_b1, ax_c):
            ax.set_xticks([0, 50, 100, 150, 200])

    fig3bc.canvas.draw()
    renderer = fig3bc.canvas.get_renderer()
    c_left = ax_c.yaxis.label.get_window_extent(renderer).x0 / (fig3bc.dpi * DOUBLE_COLUMN_WIDTH)
    fig3bc.text(c_left, heading_y, "C  EDM training (Ours)", ha="left", va="top", fontsize=8, fontweight="bold")
    save_figure(fig3bc, output / "alanine_denoiser.pdf")


def plot_gaussian_geometry(estimates, curve, exact_curve, exact_energy, path):
    """Plot Gaussian estimator convergence, geodesic in spacetime or time, and optimization curve."""
    fig, axes = create_panels(["Estimator convergence", "Gaussian geodesic", "Curve optimization"], "Gaussian validation")
    counts = np.array([row[0] for row in estimates], dtype=float)
    errors = np.array([row[2] for row in estimates], dtype=float)
    axes[0].loglog(counts, errors, "o-", label="Estimated")
    axes[0].loglog(counts, errors[0] * (counts[0] / counts) ** 2, "--", color="0.35", label=r"$O(N^{-2})$")
    axes[0].set(xlabel="Curve points $N$", ylabel="Relative error")
    axes[0].set_xticks(counts, [f"{int(n)}" for n in counts])
    axes[0].minorticks_off()
    axes[0].legend(frameon=False)

    pts = curve.points.detach().cpu().numpy()
    exact = np.asarray(exact_curve.detach().cpu())
    if pts.shape[1] == 2 and exact.ndim == 2:
        t_min = float(pts[0, 1])
        t_max = float(max(pts[:, 1].max(), exact[:, 1].max()))
        t_span = t_max - t_min
        x_lo, x_hi = t_min - 0.12 * t_span, t_max + 0.16 * t_span
        y_lo, y_hi = -1.15, 1.15
        axes[1].plot([pts[0, 1], pts[-1, 1]], [pts[0, 0], pts[-1, 0]], color="0.35", linestyle=":", label="Straight init")
        axes[1].plot(pts[:, 1], pts[:, 0], label="Spline")
        axes[1].plot(exact[:, 1], exact[:, 0], "--", color="#EF7175", label="Exact")
        axes[1].set(xlim=(x_lo, x_hi), ylim=(y_lo, y_hi), xlabel=r"Time $t$", ylabel=r"Position $x_t$")
        axes[1].legend(loc="center left", bbox_to_anchor=(0.13, 0.5), frameon=False)
    else:
        s = np.linspace(0.0, 1.0, len(pts))
        t_exact = exact[:, -1] if exact.ndim == 2 else exact
        axes[1].axhline(float(pts[0, -1]), color="0.35", linestyle=":", label="Straight init")
        axes[1].plot(s, pts[:, -1], label="Spline")
        axes[1].plot(s, t_exact, "--", color="#EF7175", label="Exact")
        axes[1].set(xlabel=r"Curve parameter $s$", ylabel=r"Time $t$")
        axes[1].legend(frameon=False)

    axes[2].plot(np.arange(len(curve.energies)), curve.energies, label="Spline")
    axes[2].axhline(exact_energy, color="#EF7175", linestyle="--", label="Exact")
    axes[2].set(xlabel="Optimizer step", ylabel="Estimated curve energy")
    axes[2].legend(frameon=False)
    save_figure(fig, path)
