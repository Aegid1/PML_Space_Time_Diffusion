"""Geodesic and transition-path report figures and table summaries, made from geodesics.pt (geometry.geodesics)."""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import mueller_brown.plotting as mbp          # mbp.ENERGY_MAX follows configure_energy_scale
import plotting.style as vu
from ala2.data import load_energy_grid, periodic_energy_spline
from ala2.plotting import VACUUM_STATE_CENTERS
from ala2.potential import EnergyMLP, RT_300K
from diffusion.denoiser import mod_pi
from geometry.transition_paths import displacement, wrap_angles
from mueller_brown.analysis import evaluate_on_grid, make_grid
from mueller_brown.plotting import MB_ENERGY_TICKS, add_mb_stationary_style, add_potential_contours
from mueller_brown.potential import X_RANGE, Y_RANGE, mueller_brown_potential


def halo(lw):  # white outline
    return [pe.Stroke(linewidth=lw, foreground="white"), pe.Normal()]


PALETTE = vu.import_scientific_palette()
GEODESIC_CMAP = LinearSegmentedColormap.from_list("geodesic", [PALETTE[0], PALETTE[2], PALETTE[8]])   # along s
STRAIGHT_STYLE = dict(color="black", lw=1.0, ls="--", label="Straight line", zorder=6, path_effects=halo(2.0))
MEP_STYLE = dict(color="white", lw=1.1, label="MEP", zorder=5, path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])
ENDPOINT_STYLE = dict(marker="o", ms=3.5, mfc="white", mec="black", mew=0.6, ls="none", zorder=6)
REFERENCE_COLOR = PALETTE[4]                                              # analytic geodesic in all figures
REFERENCE_STYLE = dict(color=REFERENCE_COLOR, lw=1.0, zorder=7, path_effects=halo(1.8))  # solid, under the learned one
PATH_STYLE = dict(color="black", lw=0.4, alpha=0.45, zorder=5, rasterized=True)
PATH_LEGEND_HANDLE = Line2D([], [], color="black", lw=1.0, alpha=0.6)
LAMBDA_LABEL = r"$\lambda=\log\,\mathrm{SNR}$"
PI_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
ENERGY_CMAP = plt.colormaps[vu.ENERGY_CMAP].with_extremes(bad="white")   # unsampled bins white


# Systems: landscape in kT (as in the Milestone-1 panels) and energy function for evaluating paths
@dataclass
class System:
    name: str
    x: np.ndarray                      # (nx,) and (ny,) grid centres; energy (nx, ny) relative free energy in kT
    y: np.ndarray
    energy: np.ndarray
    energy_fn: callable                # NumPy (M, 2) -> (M,) in kT, used for max energy along paths
    decorate: callable                 # ax -> None: contours, stationary points, labels
    vmax: float
    colorbar_ticks: tuple
    periodic: bool = False
    labels: tuple = ("x", "y")
    axis_ticks: tuple = None
    kT: float = 1.0
    energy_offset: float = 0.0         # U = energy * kT + energy_offset (Müller–Brown units)
    z_key: str = "lam"
    z_label: str = LAMBDA_LABEL

    @property
    def extent(self):
        return ((-np.pi, np.pi),) * 2 if self.periodic else ((self.x[0], self.x[-1]), (self.y[0], self.y[-1]))

    def to_potential(self, energy_in_kT):
        return np.asarray(energy_in_kT) * self.kT + self.energy_offset

    def wrap(self, xy):
        return wrap_angles(xy) if self.periodic else np.asarray(xy, dtype=np.float64)


def mueller_brown_system(kT, metadata, n=200):
    """Colour = (U - U_min)/kT of the Boltzmann distribution, as in Milestone 1; metadata from minimum_energy_path()."""
    X, Y = make_grid(X_RANGE, Y_RANGE, n)
    U = evaluate_on_grid(mueller_brown_potential, X, Y).numpy()
    u_min = float(U.min())
    rel_energy = (U - u_min) / kT

    def energy_fn(p):
        tensor = torch.as_tensor(np.asarray(p, dtype=np.float64))
        return (mueller_brown_potential(tensor).numpy() - u_min) / kT

    def decorate(ax):
        add_potential_contours(ax, X, Y)
        add_mb_stationary_style(ax, np.asarray(metadata["minima"], float), np.asarray(metadata["saddles"], float))

    return System(
        "Müller–Brown", X[:, 0].numpy(), Y[0].numpy(), rel_energy,
        energy_fn=energy_fn, decorate=decorate, vmax=mbp.ENERGY_MAX, colorbar_ticks=MB_ENERGY_TICKS,
        kT=kT, energy_offset=u_min, z_key="t", z_label=r"Time $t$",
    )


def ala2_system(energy_model, grid_path=None, n=200, kT=RT_300K):
    """Continuous periodic Boltzmann free energy from final_frame.dat; path energies from ``energy_model`` in kT."""
    ref_path = Path(grid_path) if grid_path is not None else Path(__file__).resolve().parents[2] / "data/ala2/final_frame.dat"
    spline = periodic_energy_spline(load_energy_grid(ref_path))
    centres = np.linspace(-np.pi, np.pi, n + 1)[:-1] + np.pi / n
    Xg, Yg = np.meshgrid(centres, centres, indexing="ij")
    U = spline.ev(Xg.ravel(), Yg.ravel()).reshape(n, n)
    rel_energy = (U - float(U.min())) / kT

    def eval_surrogate(p):
        angles = mod_pi(torch.as_tensor(np.asarray(p), dtype=torch.float32))
        return energy_model(angles).double().numpy()

    with torch.no_grad():
        u_min_s = eval_surrogate(np.column_stack([Xg.ravel(), Yg.ravel()])).min()

    def energy_fn(p):
        with torch.no_grad():
            return (eval_surrogate(p) - u_min_s) / kT

    def decorate(ax):
        ax.contour(centres, centres, np.minimum(rel_energy, 24.0).T, levels=np.arange(2.0, 24.1, 2.0),
                   colors="k", linewidths=0.4, alpha=0.38)
        for label, center in VACUUM_STATE_CENTERS.items():
            ax.text(*center, label, ha="center", va="center", fontsize=6.5, path_effects=halo(1.5), zorder=10)

    return System(
        "Alanine dipeptide", centres, centres, rel_energy,
        energy_fn=energy_fn, decorate=decorate, vmax=vu.ENERGY_MAX, colorbar_ticks=(0, 2, 4, 6, 8),
        periodic=True, labels=(r"$\varphi$", r"$\psi$"), axis_ticks=PI_TICKS, kT=kT,
    )


# Geometry helpers
def plot_coords(system, xy, extra=None):
    """Path in the plotting box; NaN rows where a periodic path jumps across the boundary."""
    xy = system.wrap(xy).copy()
    if not system.periodic:
        return xy if extra is None else np.column_stack([xy, extra])
    # Stabilize trajectories riding along a +-pi boundary so they don't flicker between +pi and -pi
    for d in range(xy.shape[1]):
        jumps = np.flatnonzero(np.abs(np.diff(xy[:, 1 - d])) > np.pi) + 1
        for seg in np.split(np.arange(len(xy)), jumps):
            seam = np.abs(xy[seg, d]) > np.pi - 0.01
            if seam.any() and (~seam).any():
                non_seam = seg[~seam]
                nearest = non_seam[np.argmin(np.abs(seg[seam][:, None] - non_seam), axis=1)]
                xy[seg[seam], d] = np.copysign(np.pi, xy[nearest, d])
    cols = xy if extra is None else np.column_stack([xy, extra])
    return np.insert(cols, np.where(np.abs(np.diff(xy, axis=0)).max(1) > np.pi)[0] + 1, np.nan, axis=0)


def system_summary(title, system, geodesics, stats, unit, notes=()):
    """Readable block for numbers.txt: curve energy, peak noise, and max path energies."""
    u = system.to_potential
    lines = [title, "-" * len(title), "Geodesics"]
    for name, geo in geodesics.items():
        lines.append(f"  {name:<9} E = {geo['energy']:7.2f}   lambda_min = {np.min(geo['lam']):5.2f}")
    lines += [f"  {note}" for note in notes]
    lines += [
        f"Highest energy along the paths [{unit}]",
        f"  straight line     {u(stats['straight']):7.1f}",
        f"  MEP               {u(stats['mep']):7.1f}",
        f"  transition paths  {u(stats['paths_mean']):7.1f} ± {stats['paths_std'] * system.kT:.1f}",
    ]
    return lines


def path_statistics(system, straight, mep, paths, saddle):
    """max_s U in kT of straight line, MEP and sampled paths, plus saddle-crossing fraction."""
    radius = 0.1 * np.linalg.norm(displacement(straight[0], straight[-1], system.periodic))
    e_paths = np.array([system.energy_fn(p).max() for p in paths])
    d_saddle = np.array([np.linalg.norm(displacement(saddle, p, system.periodic), axis=1).min() for p in paths])
    return dict(
        straight=system.energy_fn(straight).max(),
        mep=system.energy_fn(mep).max(),
        paths=e_paths,
        paths_mean=e_paths.mean(),
        paths_std=e_paths.std(ddof=1),
        min_dist_to_saddle=d_saddle,
        frac_through_saddle=float((d_saddle < radius).mean()),
    )


# Panels
def draw_landscape(ax, system):
    """Relative free energy in kT with the project colormap; returns the mappable for the colorbar."""
    image = ax.pcolormesh(system.x, system.y, np.ma.asarray(system.energy).T, norm=Normalize(0, system.vmax),
                          cmap=ENERGY_CMAP, shading="nearest", rasterized=True)
    system.decorate(ax)
    (x0, x1), (y0, y1) = system.extent
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel=system.labels[0], ylabel=system.labels[1], aspect="equal")
    if system.axis_ticks is not None:
        ax.set_xticks(*system.axis_ticks)
        ax.set_yticks(*system.axis_ticks)
    for spine in ax.spines.values():
        spine.set_zorder(8)
    return image


def draw_path(ax, system, xy, **style):
    coords = plot_coords(system, xy)
    return ax.plot(coords[:, 0], coords[:, 1], **style)


def colored_path(ax, coords, **kwargs):
    """Line coloured along the curve parameter s in [0, 1]; coords (N, 2) for 2D axes, (N, 3) for 3D axes."""
    coords = np.asarray(coords, dtype=float)
    segments = np.stack([coords[:-1], coords[1:]], axis=1)
    collection = Line3DCollection if coords.shape[1] == 3 else LineCollection
    lc = collection(segments, cmap=GEODESIC_CMAP, norm=Normalize(0, 1), capstyle="round", **kwargs)
    lc.set_array(np.linspace(0, 1, len(segments)))
    ax.add_collection(lc)
    return lc


def draw_endpoints(ax, system, xy, z=None):
    ends = system.wrap(np.asarray(xy)[[0, -1]])
    if z is None:
        ax.plot(ends[:, 0], ends[:, 1], **ENDPOINT_STYLE)
    else:
        ax.plot(ends[:, 0], ends[:, 1], np.asarray(z)[[0, -1]], **ENDPOINT_STYLE)


def draw_geodesic_data_space(ax, system, geo, straight, mep, reference=None):
    """Data-space panel showing straight line, MEP, optional analytic reference, and learned geodesic."""
    image = draw_landscape(ax, system)
    draw_path(ax, system, straight, **STRAIGHT_STYLE)
    draw_path(ax, system, mep, **MEP_STYLE)
    if reference is not None:
        draw_path(ax, system, reference["xy"], label=reference.get("label", "Reference"), **REFERENCE_STYLE)
    colored_path(ax, plot_coords(system, geo["xy"]), linewidths=1.4, zorder=6, path_effects=halo(2.4))
    ax.plot([], [], color=PALETTE[2], lw=1.4, label=geo.get("label", "Geodesic"))     # legend entry for the coloured line
    draw_endpoints(ax, system, geo["xy"])
    return image


def draw_geodesic_spacetime(ax, system, geos, elev=22, azim=-75):
    """3D spacetime panel oriented so up = more noise; geos[0] coloured, others solid."""
    z_vals = [np.asarray(g[system.z_key]) for g in geos]
    if system.z_key == "t":
        z_floor, z_top = float(min(v.min() for v in z_vals)), float(max(v.max() for v in z_vals)) + 0.03
    else:
        z_floor, z_top = float(max(v.max() for v in z_vals)), float(min(v.min() for v in z_vals)) - 0.5
    (x0, x1), (y0, y1) = system.extent
    raw = np.ma.filled(np.ma.asarray(system.energy, dtype=float), system.vmax)
    floor = np.minimum(raw, system.vmax)
    if system.periodic:
        x = np.r_[-np.pi, system.x, np.pi]
        y = np.r_[-np.pi, system.y, np.pi]

        def pad_periodic(arr):
            ax_x = np.vstack([0.5 * (arr[0:1] + arr[-1:]), arr, 0.5 * (arr[0:1] + arr[-1:])])
            return np.hstack([0.5 * (ax_x[:, 0:1] + ax_x[:, -1:]), ax_x, 0.5 * (ax_x[:, 0:1] + ax_x[:, -1:])])

        floor = pad_periodic(floor)
        contour_vals = pad_periodic(np.minimum(raw, 24.0))
        contour_levels = np.arange(2.0, 24.1, 2.0)
    else:
        x, y = system.x, system.y
        contour_vals = np.minimum(raw * system.kT + system.energy_offset, 100.0)
        contour_levels = 15
    Xg, Yg = np.meshgrid(x, y, indexing="ij")
    ax.contourf(Xg, Yg, floor, levels=np.linspace(0, system.vmax, 17),
                cmap=ENERGY_CMAP, zdir="z", offset=z_floor, alpha=0.9, zorder=0)
    ax.contour(Xg, Yg, contour_vals, levels=contour_levels, colors="k", linewidths=0.35, alpha=0.4,
               zdir="z", offset=z_floor, zorder=0.5)
    for k, geo in enumerate(geos):
        c = plot_coords(system, geo["xy"], extra=geo[system.z_key])
        c[(c[:, 0] < x0) | (c[:, 0] > x1) | (c[:, 1] < y0) | (c[:, 1] > y1)] = np.nan  # 3D axes do not clip
        if k == 0:
            colored_path(ax, c, linewidths=1.6, zorder=2)
        else:
            ax.plot(c[:, 0], c[:, 1], c[:, 2], color=REFERENCE_COLOR, lw=0.9, zorder=1)
    draw_endpoints(ax, system, geos[0]["xy"], z=geos[0][system.z_key])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), zlim=(z_floor, z_top))
    if system.axis_ticks:
        positions, labels = (v[::2] for v in system.axis_ticks)
        ax.set_xticks(positions, labels)
        ax.set_yticks(positions, labels)
    else:
        ax.set(xticks=[-1, 0, 1], yticks=[0, 1, 2])
    ax.zaxis.set_major_locator(plt.MaxNLocator(3))
    ax.zaxis.set_ticks_position("lower")
    ax.zaxis.set_label_position("lower")
    ax.xaxis.set_rotate_label(False)
    ax.yaxis.set_rotate_label(False)
    ax.set_xlabel(system.labels[0], labelpad=-8, rotation=0)
    ax.set_ylabel(system.labels[1], labelpad=-10, rotation=0)
    ax.zaxis.set_rotate_label(False)  # read bottom to top like a 2D y label
    ax.set_zlabel(system.z_label, labelpad=-8, rotation=90)
    ax.tick_params(pad=-3, labelsize=5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(linewidth=0.3, color="0.85")
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 0.9), zoom=1.00)


def plot_geodesics_and_paths(rows, output, max_paths_drawn=10, stride=8):
    """Combined 2-row x 3-column figure: Spacetime geodesic | Data space projection | Transition paths."""
    vu.setup_plotting()
    width = vu.DOUBLE_COLUMN_WIDTH
    box = vu.BOX_HEIGHT
    x_3d, w_3d, h_3d = 0.28, box, box
    x_geo, x_paths, w_2d = 2.11, 3.55, box
    cbar_gap, cbar_w = 0.065, vu.COLORBAR_WIDTH
    x_cbar = x_paths + w_2d + cbar_gap
    title_pad = 2.5 / 72
    head_offset = vu.ROW_HEIGHT - 0.03 - vu.BOX_BOTTOM - box
    legend_h, row_bottom_b, row_gap = 0.16, 0.24, 0.3264

    row_heights = [w_2d * (y1 - y0) / (x1 - x0) for row in rows for (x0, x1), (y0, y1) in (row["system"].extent,)]
    y_cursor = legend_h + row_bottom_b
    y_rows = []
    for idx, h_2d in enumerate(reversed(row_heights)):
        y_rows.append(y_cursor)
        y_cursor += h_2d + head_offset + (row_gap if idx < len(row_heights) - 1 else 0.03)
    y_rows.reverse()
    total_h = y_cursor
    fig = plt.figure(figsize=(width, total_h), dpi=vu.DPI)

    extra_artists = []
    aligned_pairs = []
    for letter, row, h_2d, y_2d in zip("ABCDEFGH", rows, row_heights, y_rows):
        system = row["system"]
        y_3d = y_2d - 0.11
        y_top_2d = y_2d + h_2d
        y_title = y_top_2d + title_pad
        y_head_top = y_top_2d + head_offset

        ax3d = fig.add_axes(
            [x_3d / width, y_3d / total_h, w_3d / width, h_3d / total_h],
            projection="3d",
            computed_zorder=False,
        )
        draw_geodesic_spacetime(ax3d, system, [g for g in (row["geodesic"], row.get("reference")) if g is not None])
        extra_artists.append(ax3d.zaxis.label)

        ax_geo = fig.add_axes([x_geo / width, y_2d / total_h, w_2d / width, h_2d / total_h])
        image = draw_geodesic_data_space(ax_geo, system, row["geodesic"], row["straight"], row["mep"], row.get("reference"))
        aligned_pairs.append((ax3d, ax_geo))

        ax_paths = fig.add_axes([x_paths / width, y_2d / total_h, w_2d / width, h_2d / total_h])
        draw_landscape(ax_paths, system)
        for p in np.asarray(row["paths"])[:max_paths_drawn]:
            draw_path(ax_paths, system, p[::stride], **PATH_STYLE)
        draw_path(ax_paths, system, row["mep"], **MEP_STYLE)
        ax_paths.set_ylabel("")
        ax_paths.tick_params(labelleft=False)

        cax = fig.add_axes([x_cbar / width, y_2d / total_h, cbar_w / width, h_2d / total_h])
        bar = fig.colorbar(image, cax=cax, extend="max", extendfrac=0.05)
        ticks = [t for t in system.colorbar_ticks if image.get_clim()[0] <= t <= image.get_clim()[1]]
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        cax.tick_params(length=2, pad=1)
        bar.set_label(vu.ENERGY_LABEL, labelpad=1.5)

        for x_center, title in (
            (x_3d + w_3d / 2, "Spacetime geodesic"),
            (x_geo + w_2d / 2, "Data space projection"),
            (x_paths + w_2d / 2, "Transition paths"),
        ):
            extra_artists.append(
                fig.text(x_center / width, y_title / total_h, title, ha="center", va="baseline", fontsize=7.5)
            )
        extra_artists.append(
            fig.text(0.01, y_head_top / total_h, f"{letter}  {system.name}", ha="left", va="top", fontsize=8, fontweight="bold")
        )
        if row is rows[0]:
            handles, labels = ax_geo.get_legend_handles_labels()

    leg = fig.legend(
        [*handles, PATH_LEGEND_HANDLE],
        [*labels, "Transition paths"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles) + 1,
        frameon=False,
        fontsize=6,
        handlelength=1.6,
        columnspacing=1.2,
        borderaxespad=0.0,
        borderpad=0.1,
    )
    extra_artists.append(leg)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    for ax3d, ax_geo in aligned_pairs:
        bb_3d = ax3d.xaxis.label.get_window_extent(renderer)
        bb_geo = ax_geo.xaxis.label.get_window_extent(renderer)
        dy = 0.5 * ((bb_geo.y0 + bb_geo.y1) - (bb_3d.y0 + bb_3d.y1)) / dpi
        pos = ax3d.get_position()
        ax3d.set_position([pos.x0, pos.y0 + dy / total_h, pos.width, pos.height])
    fig.canvas.draw()

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = list(fig.get_default_bbox_extra_artists()) + list(extra_artists)
    bounds = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=extra)
    if bounds.x0 < -0.02 or bounds.x1 > width + 0.02:
        raise ValueError(f"{out_path} has labels outside width {width}: [{bounds.x0:.3f}, {bounds.x1:.3f}]")
    bbox = Bbox.from_extents(0, bounds.y0 - 0.02, width, bounds.y1 + 0.02)
    for suffix in vu.FORMATS:
        fig.savefig(out_path.with_suffix("." + suffix), dpi=vu.DPI, bbox_inches=bbox, pad_inches=0)
    plt.close(fig)
    print(f"Saved {out_path.with_suffix('.pdf')}")


def make_report_figures(results, ala2_dir, output, grid_path=None):
    """Generate the geodesic overview figure and path-statistics summary from geodesics.compute (or load)."""
    vu.setup_plotting()
    output = Path(output)
    mb_results, ala2_results = results["mueller_brown"], results["ala2"]
    mb = mueller_brown_system(mb_results["kT"], mb_results["stationary"])
    energy = EnergyMLP()
    energy.load_state_dict(torch.load(Path(ala2_dir) / "energy.pt", map_location="cpu", weights_only=True))
    ala2_sys = ala2_system(energy.eval(), grid_path=grid_path)

    plot_geodesics_and_paths(
        [
            dict(system=mb, geodesic=mb_results["learned"], reference=mb_results["analytic"],
                 straight=mb_results["straight"], mep=mb_results["mep"], paths=mb_results["paths"]),
            dict(system=ala2_sys, geodesic=ala2_results["geodesic"], reference=ala2_results.get("analytic"),
                 straight=ala2_results["straight"], mep=ala2_results["mep"], paths=ala2_results["paths"]),
        ],
        output=output / "fig1_geodesics",
    )

    saddle_mb = mb_results["mep"][int(np.argmax(mb.energy_fn(mb_results["mep"])))]
    stats_mb = path_statistics(mb, mb_results["straight"], mb_results["mep"], mb_results["paths"], saddle_mb)
    stats_ala2 = path_statistics(ala2_sys, ala2_results["straight"], ala2_results["mep"], ala2_results["paths"], ala2_results["saddle"])
    e_learned, e_analytic = mb_results["energy_learned_curve"], mb_results["energy_analytic_curve"]
    lines = system_summary(
        "Müller–Brown", mb, {"learned": mb_results["learned"], "analytic": mb_results["analytic"]}, stats_mb, unit="U",
        notes=[f"learned geodesic under the analytic metric: E = {e_learned:.2f} ({100 * (e_learned / e_analytic - 1):+.1f} % vs. analytic)"],
    )
    ala2_curves = {"learned": ala2_results["geodesic"]}
    ala2_notes = []
    if ala2_results.get("analytic") is not None:
        ala2_curves["analytic"] = ala2_results["analytic"]
        e_l_ala, e_a_ala = ala2_results["energy_learned_curve"], ala2_results["energy_analytic_curve"]
        ala2_notes.append(
            f"learned geodesic under the analytic metric: E = {e_l_ala:.2f} "
            f"({100 * (e_l_ala / e_a_ala - 1):+.1f} % vs. analytic)"
        )
    if ala2_results.get("paths_analytic") is not None:
        stats_ala2_an = path_statistics(ala2_sys, ala2_results["straight"], ala2_results["mep"], ala2_results["paths_analytic"], ala2_results["saddle"])
        ala2_notes.append(
            f"analytic-geodesic transition paths max energy [k_B T]: "
            f"{stats_ala2_an['paths_mean']:.2f} ± {stats_ala2_an['paths_std']:.2f}"
        )
    lines += system_summary("Alanine dipeptide", ala2_sys, ala2_curves, stats_ala2, unit="kJ/mol, relative to the minimum", notes=ala2_notes)
    (output / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
