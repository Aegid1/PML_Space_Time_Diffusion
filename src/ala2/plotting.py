"""Ramachandran, energy-surrogate, equilibrium, and denoiser figures for alanine dipeptide (ala2)."""
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullLocator, PercentFormatter
import numpy as np

from ala2.potential import nearest_cell_indices
from plotting.style import (
    BOX_BOTTOM,
    BOX_HEIGHT,
    DOUBLE_COLUMN_WIDTH,
    ENERGY_CMAP,
    ENERGY_LABEL,
    ENERGY_MAX,
    ENERGY_TICKS,
    ROW_HEIGHT,
    add_colorbar_box,
    add_energy_colorbar,
    add_panel_headings,
    align_outer_xticklabels,
    create_colorbar,
    create_panels,
    relative_free_energy,
    save_cropped_figure,
    setup_plotting,
)

ALA2_FIGURE_HEIGHT = 2.40

RAMACHANDRAN_REGIONS = {
    "C5": (-142.5, 157.5),
    "PII": (-76.5, 154.5),
    r"$\alpha_R$": (-76.5, -16.5),
    r"$\alpha_L$": (55.5, 28.5),
}

VACUUM_STATE_CENTERS = {
    r"$C_{7\mathrm{eq}}$": np.array([-1.377, 1.094]),
    r"$C_5$": np.array([-2.577, 2.789]),
    r"$C_{7\mathrm{ax}}$": np.array([1.094, -0.882]),
}


def vacuum_state_labels(centers):
    """Map discovered basin centers in radians to the nearest vacuum ala2 state name."""
    candidates = list(VACUUM_STATE_CENTERS.items())
    labels = []
    for phi_c, psi_c in np.asarray(centers):
        center = np.array([phi_c, psi_c])
        nearest = min(
            candidates,
            key=lambda item: float(np.square(np.angle(np.exp(1j * (center - item[1])))).sum()),
        )
        labels.append(nearest[0])
    return labels


def canonical_basin_color(name, fallback_index, cycle):
    canonical = {r"$C_5$": 0, r"$C_{7\mathrm{eq}}$": 1, r"$C_{7\mathrm{ax}}$": 2}
    return cycle[canonical.get(name, fallback_index) % len(cycle)]


def ramachandran_histogram(samples, bins=89):
    """Return normalized bin masses on a periodic cell-centered angular grid.

    Cell ``k`` is centered at ``-pi + k * 2*pi/bins`` (matching the tabulated
    periodic energy grid and nearest-cell basin assignment).
    """
    samples = np.asarray(samples, dtype=np.float64)
    phi_idx, psi_idx = nearest_cell_indices(samples, (bins, bins))
    counts = np.bincount(phi_idx * bins + psi_idx, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
    spacing = 2 * np.pi / bins
    edges = -np.pi + (np.arange(bins + 1) - 0.5) * spacing
    return counts / counts.sum(), edges, edges


def plot_ramachandran_mesh(ax, free_energy, phi_edges, psi_edges, *, cmap, norm):
    """Render a periodic cell-centered Ramachandran grid, wrapping cell 0 across +/-pi."""
    phi_ext = np.append(phi_edges, phi_edges[-1] + (phi_edges[1] - phi_edges[0]))
    psi_ext = np.append(psi_edges, psi_edges[-1] + (psi_edges[1] - psi_edges[0]))
    transposed = free_energy.T
    data = np.pad(np.ma.getdata(transposed), ((0, 1), (0, 1)), mode="wrap")
    mask = np.pad(np.ma.getmaskarray(transposed), ((0, 1), (0, 1)), mode="wrap")
    return ax.pcolormesh(phi_ext, psi_ext, np.ma.array(data, mask=mask), cmap=cmap, norm=norm, rasterized=True)


def create_angles(ax, *, label_y):
    """Format a square [-pi, pi]^2 Ramachandran coordinate frame."""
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
    """Reshape a (phi, psi) flat grid to transposed (psi, phi) order and wrap one periodic cell."""
    return np.pad(np.asarray(values).reshape(shape).T, ((0, 1), (0, 1)), mode="wrap")


def visualize_ala2(angles, conformer_images, representatives, bins=60):
    """Milestone 1 overview figure: four representative conformers beside the Ramachandran plot."""
    setup_plotting()
    angles = np.asarray(angles, dtype=float)
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, ALA2_FIGURE_HEIGHT), layout="constrained")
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
    common_crop = np.s_[
        max(0, rows.min() - padding):min(occupied.shape[0], rows.max() + padding + 1),
        max(0, columns.min() - padding):min(occupied.shape[1], columns.max() + padding + 1),
    ]
    display_labels = {"C5": r"$C_5$", "PII": r"$P_{\mathrm{II}}$", r"$\alpha_R$": r"$\alpha_R$", r"$\alpha_L$": r"$\alpha_L$"}
    for index, (molecular_image, representative) in enumerate(zip(conformer_images, representatives)):
        tile = structure_ax.inset_axes([(index % 2) * 0.575, (0.5 if index < 2 else 0) - 0.02, 0.575, 0.5])
        tile.set_in_layout(False)
        tile.imshow(molecular_image[common_crop], interpolation="lanczos")
        tile.set_axis_off()
        tile.text(0.02, 0.90, display_labels[representative["label"]], transform=tile.transAxes, ha="left", va="top", fontsize=7)

    edges = np.linspace(-np.pi, np.pi, bins + 1)
    counts, phi_edges, psi_edges = np.histogram2d(angles[:, 0], angles[:, 1], bins=[edges, edges])
    free_energy = relative_free_energy(counts / counts.sum())
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    image = density_ax.pcolormesh(phi_edges, psi_edges, free_energy.T, norm=norm, cmap=cmap, rasterized=True)
    create_angles(density_ax, label_y=True)

    for representative in representatives:
        label = representative["label"]
        center = np.deg2rad(representative["angles_degrees"])
        density_ax.add_patch(
            Circle(
                center,
                radius=np.deg2rad(15),
                facecolor="none",
                edgecolor="black" if label == r"$\alpha_L$" else "white",
                linestyle="--",
                linewidth=0.7,
                zorder=5,
            )
        )
        bin_indices = tuple(
            np.clip(np.searchsorted(edges, value, side="right") - 1, 0, bins - 1)
            for edges, value in zip((phi_edges, psi_edges), center)
        )
        background = np.asarray(cmap(norm(free_energy[bin_indices])))[:3]
        label_color = "white" if label != r"$\alpha_L$" and background @ np.array([0.2126, 0.7152, 0.0722]) < 0.5 else "black"
        density_ax.text(*center, display_labels[label], ha="center", va="center", fontsize=7, color=label_color, zorder=6)

    add_energy_colorbar(fig, image, density_ax, extend="max")
    return fig


def plot_ramachandran_and_energy_fit(ramachandran_samples, grid, fit, path, *, states, basin_labels, bins=89):
    """Plot the Boltzmann Ramachandran distribution beside Reference/Prediction energy surfaces (Figure 1B/C)."""
    setup_plotting()
    box = BOX_HEIGHT
    row_height = BOX_BOTTOM + box + 0.34
    cbar_w = 0.055
    x_b, cbar1_x, x_c1, x_c2, cbar2_x = 0.44, 1.735, 2.22, 3.63, 4.925

    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, row_height))
    heading_y = (row_height - 0.03) / row_height
    fig.text(0.01, heading_y, "B  Ramachandran plot", ha="left", va="top", fontsize=8, fontweight="bold")

    ax_b = fig.add_axes([x_b / DOUBLE_COLUMN_WIDTH, BOX_BOTTOM / row_height, box / DOUBLE_COLUMN_WIDTH, box / row_height])
    norm_ram = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap_ram = plt.colormaps[ENERGY_CMAP].copy()
    cmap_ram.set_bad("white")
    density, phi_edges, psi_edges = ramachandran_histogram(ramachandran_samples, bins=bins)
    image_b = plot_ramachandran_mesh(ax_b, relative_free_energy(density), phi_edges, psi_edges, cmap=cmap_ram, norm=norm_ram)
    create_angles(ax_b, label_y=True)
    ax_b.set_ylabel(r"$\psi$", labelpad=1.0)

    phi_vals = np.asarray(grid.phi, dtype=float)
    psi_vals = np.asarray(grid.psi, dtype=float)
    phi_ext = np.r_[phi_vals[-1] - 2 * np.pi, phi_vals, phi_vals[0] + 2 * np.pi]
    psi_ext = np.r_[psi_vals[-1] - 2 * np.pi, psi_vals, psi_vals[0] + 2 * np.pi]
    basin_masks = [
        np.pad((basin_labels == basin_id).astype(float), 1, mode="wrap")
        for basin_id in np.unique(basin_labels)
    ]
    for color, width, zorder in (("white", 1.5, 4), ("black", 0.75, 5)):
        for mask_ext in basin_masks:
            ax_b.contour(phi_ext, psi_ext, mask_ext.T, levels=[0.5], colors=color, linewidths=width, zorder=zorder)
    halo = [pe.withStroke(linewidth=1.5, foreground="white")]
    for label, (phi_c, psi_c) in states:
        ax_b.text(phi_c, psi_c, label, ha="center", va="center", fontsize=6.0, color="black", path_effects=halo, zorder=6)

    add_colorbar_box(
        fig,
        image_b,
        [cbar1_x / DOUBLE_COLUMN_WIDTH, BOX_BOTTOM / row_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / row_height],
        ENERGY_LABEL,
        extend="max",
        ticks=ENERGY_TICKS,
    )

    phi = np.r_[grid.phi, grid.phi[0] + 2 * np.pi]
    psi = np.r_[grid.psi, grid.psi[0] + 2 * np.pi]
    vmin, vmax = float(grid.energies.min()), float(grid.energies.max())
    norm_e = Normalize(vmin=vmin, vmax=vmax)
    contour_levels = np.linspace(vmin, vmax, 20)

    axes_c = []
    mappable_c = None
    for xc, title, values in zip((x_c1, x_c2), ("Reference", "Prediction"), (grid.energies, fit["prediction"])):
        ax_c = fig.add_axes([xc / DOUBLE_COLUMN_WIDTH, BOX_BOTTOM / row_height, box / DOUBLE_COLUMN_WIDTH, box / row_height])
        ax_c.set_title(title, fontsize=7.5, pad=2.5)
        mesh = create_periodic_mesh(values, grid.shape)
        mappable_c = ax_c.pcolormesh(phi, psi, mesh, cmap="viridis", norm=norm_e, rasterized=True)
        ax_c.contour(phi, psi, mesh, levels=contour_levels, colors="k", linewidths=0.35, alpha=0.45)
        create_angles(ax_c, label_y=False)
        axes_c.append(ax_c)

    add_colorbar_box(
        fig,
        mappable_c,
        [cbar2_x / DOUBLE_COLUMN_WIDTH, BOX_BOTTOM / row_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / row_height],
        r"$U\ [\mathrm{kJ\,mol}^{-1}]$",
        ticks=MaxNLocator(nbins=5),
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    c_left = min(
        axes_c[0].get_window_extent(renderer).x0,
        axes_c[0].get_xticklabels()[0].get_window_extent(renderer).x0,
    ) / (fig.dpi * DOUBLE_COLUMN_WIDTH)
    fig.text(c_left, heading_y, "C  Energy surrogate model", ha="left", va="top", fontsize=8, fontweight="bold")
    save_cropped_figure(fig, path)


def plot_equilibrium_three_setups(rows_spec, path, *, bins=89):
    """Plot a 3-row x 3-column equilibrium comparison: [Reference | MD simulation | Cumulative populations] (Figure 2)."""
    setup_plotting()
    box = BOX_HEIGHT
    total_height = 6.08
    row_bottoms = [4.44, 2.46, 0.48]
    col1_x, col2_x, cbar_x, cbar_w, col3_x, col3_w = 0.44, 1.92, 3.22, 0.055, 3.97, box

    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, total_height))
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    legend_handles = {}
    for row_idx, (y0, spec) in enumerate(zip(row_bottoms, rows_spec)):
        heading_y = (y0 + box + 0.31) / total_height
        fig.text(0.01, heading_y, spec["heading"], ha="left", va="top", fontsize=8.0, fontweight="bold")

        image = None
        for col_idx, (cx, ctitle, samples) in enumerate(
            zip((col1_x, col2_x), ("Reference", "MD simulation"), (spec["tab_samples"], spec["sim_samples"]))
        ):
            ax = fig.add_axes([cx / DOUBLE_COLUMN_WIDTH, y0 / total_height, box / DOUBLE_COLUMN_WIDTH, box / total_height])
            ax.set_title(ctitle, fontsize=7.5, pad=2.5)
            density, phi_edges, psi_edges = ramachandran_histogram(samples, bins=bins)
            image = plot_ramachandran_mesh(ax, relative_free_energy(density), phi_edges, psi_edges, cmap=cmap, norm=norm)
            create_angles(ax, label_y=(col_idx == 0))
            ax.set_xlabel(r"$\varphi$", labelpad=1.5)

        add_colorbar_box(
            fig,
            image,
            [cbar_x / DOUBLE_COLUMN_WIDTH, y0 / total_height, cbar_w / DOUBLE_COLUMN_WIDTH, box / total_height],
            ENERGY_LABEL,
            extend="max",
            ticks=ENERGY_TICKS,
        )

        ax_pop = fig.add_axes([col3_x / DOUBLE_COLUMN_WIDTH, y0 / total_height, col3_w / DOUBLE_COLUMN_WIDTH, box / total_height])
        ax_pop.set_title("Cumulative basin populations", fontsize=7.5, pad=2.5)
        eq = spec["eq"]
        burn_in = spec.get("burn_in", 0)
        has_burn_in = burn_in > 0
        steps = np.asarray(eq["langevin_steps"]) if has_burn_in else np.r_[0, np.asarray(eq["langevin_steps"])]
        if has_burn_in:
            ax_pop.axvspan(0.0, float(burn_in), color="0.93", zorder=0)
            ax_pop.axvline(float(burn_in), color="0.45", linestyle=":", linewidth=0.75, zorder=2)
            ax_pop.text(0.5 * float(burn_in), 0.695, "Burn-in", ha="center", va="top", fontsize=5.0, color="0.35", zorder=4)
            burn_in_steps = np.asarray(spec["burn_in_steps"])
            burn_in_fracs = np.asarray(spec["burn_in_fractions"])

        for i, (ref, name) in enumerate(zip(eq["boltzmann_weights"], spec["names"])):
            color = canonical_basin_color(name, i, cycle)
            fracs = np.asarray(eq["cumulative_fractions"][:, i])
            if has_burn_in:
                ax_pop.plot(burn_in_steps, burn_in_fracs[:, i], color=color, alpha=0.55, linewidth=0.75, zorder=2.5)
            else:
                fracs = np.r_[eq["initial_fractions"][i], fracs]
            line, = ax_pop.plot(steps, fracs, color=color, label=name, zorder=3)
            ax_pop.axhline(float(ref), color=color, linestyle="--")
            if row_idx == len(rows_spec) - 1:
                legend_handles[name] = line

        end_step = float(steps[-1])
        tick_step = 2500 if end_step <= 6000 else 5000
        ax_pop.set(ylim=(-0.03, 0.72), xlim=(0.0, end_step))
        ax_pop.set_ylabel("Population [%]", labelpad=3.0)
        ax_pop.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax_pop.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
        ax_pop.set_xticks(np.arange(0, int(end_step) + 1, tick_step))
        align_outer_xticklabels(ax_pop)
        ax_pop.set_xlabel("Simulation steps per chain", labelpad=1.5)

    ordered_names = [n for n in (r"$C_5$", r"$C_{7\mathrm{eq}}$", r"$C_{7\mathrm{ax}}$") if n in legend_handles]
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

    save_cropped_figure(fig, path)


def plot_denoiser_comparison(
    train,
    generated_baseline,
    generated_edm,
    baseline_history,
    baseline_schedule,
    edm_history,
    output,
    *,
    bins=89,
):
    """Plot Figure 3A (Ramachandran comparison) and Figure 3B/C (Baseline vs. EDM training)."""
    setup_plotting()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    fig3a, axes3a = create_panels(
        ["Training data", "Baseline (Karczewski et al., 2026)", "EDM (Ours)"],
        "A  Ramachandran plots",
        with_colorbar=True,
    )
    norm = Normalize(vmin=0, vmax=ENERGY_MAX)
    cmap = plt.colormaps[ENERGY_CMAP].copy()
    cmap.set_bad("white")
    image = None
    for idx, (ax, samples) in enumerate(zip(axes3a, (train, generated_baseline, generated_edm))):
        density, phi_edges, psi_edges = ramachandran_histogram(samples, bins=bins)
        image = plot_ramachandran_mesh(ax, relative_free_energy(density), phi_edges, psi_edges, cmap=cmap, norm=norm)
        create_angles(ax, label_y=(idx == 0))
    create_colorbar(fig3a, image, axes3a[-1], ENERGY_LABEL, extend="max", ticks=ENERGY_TICKS)
    save_cropped_figure(fig3a, output / "ala2_ramachandran.pdf")

    fig3bc, (ax_b1, ax_b2, ax_c) = create_panels(
        ["Training loss", "Log-SNR proposal", "Training loss"],
        "B  Baseline training (Karczewski et al., 2026)",
    )
    heading_y = (ROW_HEIGHT - 0.03) / ROW_HEIGHT

    base_epochs = np.arange(1, len(baseline_history["train"]) + 1)
    ax_b1.plot(base_epochs, baseline_history["train"])
    ax_b1.set(xlabel="Epoch", ylabel="Loss [arb. units]", yscale="log")
    ax_b1.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_b1.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.5, 2.0, 3.0, 5.0)))
    ax_b1.yaxis.set_minor_formatter(FormatStrFormatter("%g"))

    edges = np.asarray(baseline_schedule["bin_edges"])
    stairs_artist = ax_b2.stairs(baseline_schedule["density"], edges, linewidth=plt.rcParams["lines.linewidth"])
    ax_b2.axhline(1.0 / (edges[-1] - edges[0]), color="0.35", linestyle="--")
    ax_b2.set(xlabel=r"Log-SNR $\lambda$", ylabel=r"$q(\lambda)$", xlim=(float(edges[0]), float(edges[-1])))
    ax_b2.set_ylim(bottom=0.0)
    ax_b2.set_xticks([-12, -6, 0, 6, 12])
    align_outer_xticklabels(ax_b2)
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

    edm_epochs = np.arange(1, len(edm_history["train"]) + 1)
    ax_c.plot(edm_epochs, edm_history["train"])
    ax_c.set(xlabel="Epoch", ylabel="Loss [arb. units]", yscale="log")
    ax_c.yaxis.set_major_locator(LogLocator(base=10, subs=np.arange(1.0, 2.0, 0.1)))
    ax_c.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax_c.yaxis.set_minor_locator(NullLocator())
    if len(edm_epochs) >= 200:
        for ax in (ax_b1, ax_c):
            ax.set_xticks([0, 50, 100, 150, 200])

    fig3bc.canvas.draw()
    renderer = fig3bc.canvas.get_renderer()
    c_left = ax_c.yaxis.label.get_window_extent(renderer).x0 / (fig3bc.dpi * DOUBLE_COLUMN_WIDTH)
    fig3bc.text(c_left, heading_y, "C  EDM training (Ours)", ha="left", va="top", fontsize=8, fontweight="bold")
    save_cropped_figure(fig3bc, output / "ala2_denoiser.pdf")
