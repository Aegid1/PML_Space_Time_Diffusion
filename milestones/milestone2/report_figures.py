"""Milestone 2 report figures and table rows, made from geodesics.pt (milestones.milestone2.geodesics).

1. plot_geodesic_overview   rows = systems; spacetime (x, y, lam) | data space (straight line, MEP, geodesic)
2. plot_geodesic_runs       Müller–Brown: runs + analytic geodesic | noise profile lam(s)
3. plot_transition_paths    sampled paths with straight line and MEP, one panel per system
4. plot_geodesic_errors     Müller–Brown: t(s) of learned and analytic geodesic | free-energy error dF(s) along the learned one
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

import visualization.utils as vu
import mueller_brown.plotting as mbp          # mbp.ENERGY_MAX follows configure_energy_scale
from alanine_dipeptide.plotting import RAMACHANDRAN_REGIONS
from alanine_dipeptide.potential import EnergyMLP
from diffusion.denoiser import mod_pi
from geometry.plotting import ENDPOINT_STYLE, MEP_STYLE, PALETTE, STRAIGHT_STYLE, TRANSITION_STYLE, colored_path
from geometry.transition_paths import displacement, reactive_segment, wrap_angles
from mueller_brown.analysis import boltzmann_probabilities, evaluate_on_grid, grid_to_points, make_grid
from mueller_brown.plotting import MB_ENERGY_TICKS, add_mb_stationary_style, add_potential_contours
from mueller_brown.potential import X_RANGE, Y_RANGE, mueller_brown_potential


def halo(lw):  # white outline as in geometry.plotting
    return [pe.Stroke(linewidth=lw, foreground="white"), pe.Normal()]


LEGEND_STYLE = dict(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", handlelength=1.4,
                    fontsize=5, borderpad=0.3, labelspacing=0.2)
REFERENCE_COLOR = PALETTE[4]                                              # analytic geodesic in all figures
REFERENCE_STYLE = dict(color=REFERENCE_COLOR, lw=1.0, zorder=7, path_effects=halo(1.8))  # solid, under the learned one
RUN_COLORS = [PALETTE[2], PALETTE[0], PALETTE[6], PALETTE[9], PALETTE[3], PALETTE[1]]
# Figure 3 on the turbo colormap: paths white (as usual for trajectories on free-energy surfaces), straight line black
PATH_COLOR = "#E0119D"
PATH_STYLE = {**TRANSITION_STYLE, "color": PATH_COLOR, "lw": 0.5, "alpha": 0.6, "path_effects": [], "rasterized": True}
PATH_STRAIGHT_STYLE = {**STRAIGHT_STYLE, "color": "black"}
PATH_LEGEND_HANDLE = Line2D([], [], color=PATH_COLOR, lw=1.0)
LAMBDA_LABEL = r"$\lambda=\log\,\mathrm{SNR}$"
S_LABEL = r"curve parameter $s$"
PI_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])  # as in alanine_dipeptide/plotting.py
REGION_LABELS = {"C5": r"$C_5$", "PII": r"$P_{\mathrm{II}}$"}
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
    density = boltzmann_probabilities(grid_to_points(X, Y), kT).reshape(X.shape).numpy()
    u_min = float(evaluate_on_grid(mueller_brown_potential, X, Y).min())
    as_tensor = lambda p: torch.as_tensor(np.asarray(p, dtype=np.float64))

    def decorate(ax):
        add_potential_contours(ax, X, Y)
        add_mb_stationary_style(ax, np.asarray(metadata["minima"], float), np.asarray(metadata["saddles"], float))

    return System("Müller–Brown", X[:, 0].numpy(), Y[0].numpy(), vu.relative_free_energy(density),
                  energy_fn=lambda p: (mueller_brown_potential(as_tensor(p)).numpy() - u_min) / kT,
                  decorate=decorate, vmax=mbp.ENERGY_MAX, colorbar_ticks=MB_ENERGY_TICKS, kT=kT, energy_offset=u_min)


def alanine_system(angles, energy_model=None, bins=60, smooth=1.0):
    """Colour = histogram free energy as in visualize_alanine_dipeptide (angles: (n, 2) dihedrals in radians).
    Path energies come from the surrogate ``energy_model`` (kT, as used for the transition paths) if given,
    otherwise from the periodically smoothed histogram."""
    counts, edges, _ = np.histogram2d(*wrap_angles(angles).T, bins=bins, range=[[-np.pi, np.pi]] * 2)
    centres, h = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    cap = vu.ENERGY_MAX + 4.0
    free = np.minimum(np.ma.filled(vu.relative_free_energy(gaussian_filter(counts, smooth, mode="wrap")), cap), cap)
    if energy_model is None:
        axis = np.concatenate([[centres[0] - h], centres, [centres[-1] + h]])  # one wrapped cell on every side
        interpolate = RegularGridInterpolator((axis, axis), np.pad(free, 1, mode="wrap"))
        energy_fn = lambda p: interpolate(wrap_angles(p))
    else:
        surrogate = lambda p: energy_model(mod_pi(torch.as_tensor(np.asarray(p), dtype=torch.float32))).double().numpy()
        with torch.no_grad():
            u_min = surrogate(np.stack(np.meshgrid(centres, centres, indexing="ij"), -1).reshape(-1, 2)).min()

        def energy_fn(p):
            with torch.no_grad():
                return surrogate(p) - u_min

    def decorate(ax):
        ax.contour(centres, centres, np.minimum(free, vu.ENERGY_MAX).T, levels=8, colors="k", linewidths=0.4, alpha=0.4)
        for label, center in RAMACHANDRAN_REGIONS.items():
            ax.text(*np.deg2rad(center), REGION_LABELS.get(label, label), ha="center", va="center", fontsize=6.5,
                    path_effects=halo(1.5), zorder=10)

    return System("Alanine dipeptide", centres, centres, vu.relative_free_energy(counts / (counts.sum() * h ** 2)),
                  energy_fn=energy_fn, decorate=decorate, vmax=vu.ENERGY_MAX, colorbar_ticks=(0, 2, 4, 6, 8),
                  periodic=True, labels=(r"$\varphi$", r"$\psi$"), axis_ticks=PI_TICKS)


# Geometry helpers
def plot_coords(system, xy, extra=None):
    """Path in the plotting box; NaN rows where a periodic path jumps across the boundary."""
    xy = system.wrap(xy)
    cols = xy if extra is None else np.column_stack([xy, extra])
    if not system.periodic:
        return cols
    return np.insert(cols, np.where(np.abs(np.diff(xy, axis=0)).max(1) > np.pi)[0] + 1, np.nan, axis=0)


def geodesic_summary(geo):
    """Highest noise level along the geodesic and where it is reached; energy under the own and the analytic metric."""
    i = int(np.argmin(geo["lam"]))
    return dict(label=geo.get("label", ""), energy=geo.get("energy"), energy_analytic=geo.get("energy_analytic"),
                lam_min=float(geo["lam"][i]), sigma_over_alpha=float(np.exp(-geo["lam"][i] / 2)),
                s_top=i / (len(geo["lam"]) - 1), x_top=geo["xy"][i].tolist())


def path_statistics(system, straight, mep, paths, saddle, radius=None):
    """max_s U in kT of straight line, MEP and every sampled path, and the share of sampled paths closer than `radius`
    to the saddle (default 10 % of |A - B|)."""
    radius = 0.1 * np.linalg.norm(displacement(straight[0], straight[-1], system.periodic)) if radius is None else radius
    e_paths = np.array([system.energy_fn(p).max() for p in paths])
    d_saddle = np.array([np.linalg.norm(displacement(saddle, p, system.periodic), axis=1).min() for p in paths])
    return dict(straight=system.energy_fn(straight).max(), mep=system.energy_fn(mep).max(), paths=e_paths,
                paths_mean=e_paths.mean(), paths_std=e_paths.std(ddof=1), min_dist_to_saddle=d_saddle, frac_through_saddle=float((d_saddle < radius).mean()))


def latex_row(name, stats, system):
    """Table row in the potential units of the system (Müller–Brown: U, alanine: kT): max energy of straight line,
    MEP, sampled paths (mean ± std) and share of paths through the saddle."""
    u = system.to_potential
    return (f"{name} & {u(stats['straight']):.1f} & {u(stats['mep']):.1f} & ${u(stats['paths_mean']):.1f} \\pm "
            f"{stats['paths_std'] * system.kT:.1f}$ & {100 * stats['frac_through_saddle']:.0f}\\,\\% \\\\")


# Panels
def draw_landscape(ax, system):
    """Relative free energy in kT with the project colormap; returns the mappable for add_energy_colorbar."""
    image = ax.pcolormesh(system.x, system.y, np.ma.asarray(system.energy).T, norm=Normalize(0, system.vmax),
                          cmap=ENERGY_CMAP, shading="nearest", rasterized=True)
    system.decorate(ax)
    (x0, x1), (y0, y1) = system.extent
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel=system.labels[0], ylabel=system.labels[1], aspect="equal")
    if system.axis_ticks is not None:
        ax.set_xticks(*system.axis_ticks)
        ax.set_yticks(*system.axis_ticks)
    return image


def draw_path(ax, system, xy, **style):
    coords = plot_coords(system, xy)
    return ax.plot(coords[:, 0], coords[:, 1], **style)


def draw_endpoints(ax, system, xy, z=None, **style):
    ends = system.wrap(np.asarray(xy)[[0, -1]])
    ax.plot(*ends.T, *([] if z is None else [np.asarray(z)[[0, -1]]]), **{**ENDPOINT_STYLE, **style})


def draw_geodesic_data_space(ax, system, geo, straight=None, mep=None, reference=None, legend=True):
    """Data-space panel in the style of plot_geodesic_data_space (figures.py), plus an optional reference geodesic."""
    image = draw_landscape(ax, system)
    for xy, style in ((straight, STRAIGHT_STYLE), (mep, MEP_STYLE)):
        if xy is not None:
            draw_path(ax, system, xy, **style)
    if reference is not None:
        draw_path(ax, system, reference["xy"], label=reference.get("label", "Reference"), **REFERENCE_STYLE)
    colored_path(ax, plot_coords(system, geo["xy"]), linewidths=1.4, zorder=6, path_effects=halo(2.4))
    ax.plot([], [], color=PALETTE[2], lw=1.4, label=geo.get("label", "Geodesic"))     # legend entry for the coloured line
    draw_endpoints(ax, system, geo["xy"])
    if legend:
        ax.legend(**LEGEND_STYLE)
    return image


def draw_geodesic_spacetime(ax, system, geos, elev=20, azim=40):
    """3D panel as plot_geodesic_spacetime (figures.py), lam inverted (up = more noise); geos[0] coloured, others dashed."""
    lam_floor, lam_top = max(np.max(g["lam"]) for g in geos), min(np.min(g["lam"]) for g in geos) - 0.5
    (x0, x1), (y0, y1) = system.extent
    floor = np.minimum(np.ma.filled(np.ma.asarray(system.energy, dtype=float), system.vmax), system.vmax)
    ax.contourf(*np.meshgrid(system.x, system.y, indexing="ij"), floor, levels=np.linspace(0, system.vmax, 17),
                cmap=ENERGY_CMAP, zdir="z", offset=lam_floor, alpha=0.9, zorder=0)
    for k, geo in enumerate(geos):
        c = plot_coords(system, geo["xy"], extra=geo["lam"])
        c[(c[:, 0] < x0) | (c[:, 0] > x1) | (c[:, 1] < y0) | (c[:, 1] > y1)] = np.nan  # 3D axes do not clip
        if k == 0:  # (shadow line on the floor removed)
            colored_path(ax, c, linewidths=1.6, zorder=2)
        else:
            ax.plot(c[:, 0], c[:, 1], c[:, 2], color=REFERENCE_COLOR, lw=0.9, zorder=1)
    draw_endpoints(ax, system, geos[0]["xy"], z=geos[0]["lam"])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), zlim=(lam_floor, lam_top))
    if system.axis_ticks:
        positions, labels = (v[::2] for v in system.axis_ticks)
        ax.set_xticks(positions, labels)
        ax.set_yticks(positions, labels)
    else:
        ax.set(xticks=[-1, 0, 1], yticks=[0, 1, 2])
    ax.zaxis.set_major_locator(plt.MaxNLocator(3))
    ax.set_xlabel(system.labels[0], labelpad=-8)
    ax.set_ylabel(system.labels[1], labelpad=-8)
    ax.zaxis.set_rotate_label(False)  # read bottom to top like a 2D y label
    ax.set_zlabel(LAMBDA_LABEL, labelpad=-6, rotation=90)
    ax.tick_params(pad=-3, labelsize=5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(linewidth=0.3, color="0.85")
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 0.9), zoom=1.1)


def finish(fig, titles, output):
    if titles:
        vu.add_panel_headings(fig, titles)
    if output is not None:
        vu.save(fig, output)
    return fig


# Figures
def plot_geodesic_overview(rows, output=None, row_height=vu.FIGURE_HEIGHT):
    """Figure 1. rows: dicts with system, geodesic and optional reference, straight, mep. One row per system with the
    heading "A  <system>" (A on top, B below) and the panels "Spacetime" (lam over the landscape) | "Data space"."""
    fig = vu.new_figure(height=row_height * len(rows))
    for letter, subfig, row in zip("ABCDEFGH", np.atleast_1d(fig.subfigures(len(rows), 1, hspace=0.02)), rows):
        system = row["system"]
        ax3d = subfig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
        draw_geodesic_spacetime(ax3d, system, [g for g in (row["geodesic"], row.get("reference")) if g is not None])
        ax = subfig.add_subplot(1, 2, 2)
        image = draw_geodesic_data_space(ax, system, row["geodesic"], row.get("straight"), row.get("mep"),
                                         row.get("reference"), legend=row is rows[0])
        vu.add_energy_colorbar(subfig, image, ax, extend="max", ticks=system.colorbar_ticks)
        ax3d.set_title("Spacetime", fontsize=7)
        ax.set_title("Data space", fontsize=7)
        vu.add_panel_headings(subfig, [f"{letter}  {system.name}"])
    return finish(fig, None, output)


def plot_geodesic_runs(rows, output=None, row_height=vu.FIGURE_HEIGHT):
    """Figure 2. rows: dicts with system, runs and optional mep. One row per system with the heading "A  <system>"
    (A on top, B below): geodesics from start points scattered around the first minimum | noise profile lam(s).
    Legend: energy of every run under the learned metric (the runs connect different end points)."""
    fig = vu.new_figure(height=row_height * len(rows))
    for letter, subfig, row in zip("ABCDEFGH", np.atleast_1d(fig.subfigures(len(rows), 1, hspace=0.02)), rows):
        system = row["system"]
        ax_x, ax_l = subfig.subplots(1, 2)
        draw_landscape(ax_x, system)
        if row.get("mep") is not None:
            draw_path(ax_x, system, row["mep"], **MEP_STYLE)
        for k, geo in enumerate(row["runs"]):
            color = RUN_COLORS[k % len(RUN_COLORS)]
            draw_path(ax_x, system, geo["xy"], color=color, lw=1.0, zorder=7, path_effects=halo(1.8))
            draw_endpoints(ax_x, system, geo["xy"], mfc=color, ms=2.5)
            label = geo.get("label", f"run {k + 1}")
            label = label if geo.get("energy") is None else f"{label} ($E$={geo['energy']:.1f})"
            ax_l.plot(np.linspace(0, 1, len(geo["lam"])), geo["lam"], color=color, lw=1.0, label=label)
        ax_l.invert_yaxis()                                            # up = more noise, as in the 3D panels
        ax_l.set(xlabel=S_LABEL, ylabel=LAMBDA_LABEL, xlim=(0, 1))
        ax_l.legend(loc="best", fontsize=4.5, frameon=False, handlelength=1.2, labelspacing=0.15)
        ax_x.set_title("Geodesics", fontsize=7)
        ax_l.set_title("Noise profile", fontsize=7)
        vu.add_panel_headings(subfig, [f"{letter}  {system.name}"])
    return finish(fig, None, output)


def plot_transition_paths(rows, output=None, height=vu.FIGURE_HEIGHT, stride=8, max_paths_drawn=10, radius=0.2):
    """Figure 3. rows: dicts with system, straight, mep, paths. Only the reactive part of each path is drawn (last exit
    from basin A to first entry into B, basin radius ``radius``), every ``stride``-th state."""
    fig = vu.new_figure(height=height)
    axes = np.atleast_1d(fig.subplots(1, len(rows)))
    for ax, row in zip(axes, rows):
        image = draw_landscape(ax, row["system"])
        straight = np.asarray(row["straight"])
        for p in np.asarray(row["paths"])[:max_paths_drawn]:
            # draw_path(ax, row["system"], p[::stride], **PATH_STYLE)

            segment = reactive_segment(p, straight[0], straight[-1], radius, row["system"].periodic) # TODO was ist das und wie sieht es ohne dem aus
            if segment is not None:
                draw_path(ax, row["system"], segment[::stride], **PATH_STYLE)

        draw_path(ax, row["system"], row["straight"], **PATH_STRAIGHT_STYLE)
        draw_path(ax, row["system"], row["mep"], **MEP_STYLE)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend([PATH_LEGEND_HANDLE, *handles], ["Transition paths", *labels], **LEGEND_STYLE)
    vu.add_energy_colorbar(fig, image, axes.tolist(), extend="max", ticks=rows[0]["system"].colorbar_ticks)
    return finish(fig, [f"{'ABCD'[k]}  {row['system'].name}" for k, row in enumerate(rows)], output)


def plot_geodesic_errors(learned, error, reference=None, output=None, height=vu.FIGURE_HEIGHT):
    """Figure 4, both panels over s, i.e. along the spacetime points (x_s, t_s): A: t(s) of the learned geodesic (and the
    analytic one for comparison); B: free-energy error dF(s) along the learned geodesic (free_energy_error_along)."""
    fig = vu.new_figure(height=height)
    ax_t, ax_f = fig.subplots(1, 2, sharex=True)
    for geo, color in ((learned, PALETTE[2]), (reference, REFERENCE_COLOR)):
        if geo is not None:
            ax_t.plot(np.linspace(0, 1, len(geo["t"])), geo["t"], color=color, lw=1.0, label=geo.get("label"))
    ax_f.plot(np.linspace(0, 1, len(error)), error, color=PALETTE[2], lw=1.0)
    ax_f.axhline(0, color="black", lw=0.5, ls=":")
    ax_t.set(xlabel=S_LABEL, ylabel=r"diffusion time $t$", xlim=(0, 1))
    ax_f.set(xlabel=S_LABEL, ylabel=r"$\Delta F$ / $k_BT$")
    ax_t.legend(fontsize=5, frameon=False, handlelength=1.4)
    return finish(fig, ["A  Noise level along the geodesic", "B  Error along the learned geodesic"], output)


def make_report_figures(results, angles, alanine_dir, output):
    """Figures 1-4 and the table rows from the results of geodesics.compute (or geodesics.load)."""
    vu.setup_plotting()
    output = Path(output)
    mb_results, aldp_results = results["mueller_brown"], results["alanine_dipeptide"]
    mb = mueller_brown_system(mb_results["kT"], mb_results["stationary"])
    energy = EnergyMLP()
    energy.load_state_dict(torch.load(Path(alanine_dir) / "energy.pt", map_location="cpu", weights_only=True))
    aldp = alanine_system(angles, energy.eval())

    plot_geodesic_overview([
        dict(system=mb, geodesic=mb_results["learned"], reference=mb_results["analytic"],
             straight=mb_results["straight"], mep=mb_results["mep"]),
        dict(system=aldp, geodesic=aldp_results["geodesic"], straight=aldp_results["straight"],
             mep=aldp_results["mep"])],
        output / "fig1_geodesics")
    plot_geodesic_runs([dict(system=mb, runs=mb_results["runs"], mep=mb_results["mep"]),
                        dict(system=aldp, runs=aldp_results["runs"], mep=aldp_results["mep"])],
                       output / "fig2_runs")
    plot_transition_paths([
        dict(system=mb, straight=mb_results["straight"], mep=mb_results["mep"], paths=mb_results["paths"]),
        dict(system=aldp, straight=aldp_results["straight"], mep=aldp_results["mep"], paths=aldp_results["paths"])],
        output / "fig3_transition_paths")
    plot_geodesic_errors(mb_results["learned"], mb_results["error_learned"], reference=mb_results["analytic"],
                         output=output / "fig4_geodesic_errors")

    lines = [str(geodesic_summary(g)) for g in (mb_results["learned"], mb_results["analytic"], *mb_results["runs"][1:], aldp_results["geodesic"])]
    error = np.abs(mb_results["error_learned"])
    lines.append(f"|dF| along the learned geodesic: mean {error.mean():.3f} kT, max {error.max():.3f} kT")
    lines.append(f"analytic metric: E(learned curve) = {mb_results['energy_learned_curve']:.2f}, "
                 f"E(analytic geodesic) = {mb_results['energy_analytic_curve']:.2f}")
    saddle_mb = mb_results["mep"][int(np.argmax(mb.energy_fn(mb_results["mep"])))]
    lines.append(latex_row("Müller–Brown", path_statistics(mb, mb_results["straight"], mb_results["mep"], mb_results["paths"], saddle_mb), mb))
    lines.append(latex_row("Alanine dipeptide", path_statistics(aldp, aldp_results["straight"], aldp_results["mep"], aldp_results["paths"], aldp_results["saddle"]), aldp))
    (output / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
