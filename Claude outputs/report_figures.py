"""Report figures for Milestone 2 (reuses the project helpers without changes). Inputs: geodesic = dict(xy, t,
lam = log SNR, label, energy) from geodesic_dict; paths (n_paths, T, 2); straight, mep (M, 2).
1. plot_geodesic_overview   rows = systems; spacetime (x, y, lam) | data space (straight line, MEP, geodesic)
2. plot_geodesic_runs       Müller–Brown: runs + analytic geodesic | noise profile lam(s) | denoiser error
3. plot_transition_paths    sampled paths with straight line and MEP, one panel per system
4. plot_geodesic_errors     Müller–Brown: t(s) of learned and analytic geodesic | free-energy error dF(s) along the learned one
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))   # figures.py imports AnalyticDenoiser / vp_linear directly

import visualization.utils as vu
import mueller_brown.mueller_brown_plotting as mbp          # mbp.ENERGY_MAX follows configure_energy_scale
from mueller_brown.mueller_brown_analysis import make_grid, grid_to_points, evaluate_on_grid, boltzmann_probabilities, minimum_energy_path
from mueller_brown.mueller_brown_plotting import add_potential_contours, _add_mb_stationary_style, MB_ENERGY_TICKS
from mueller_brown.mueller_brown_potential import mueller_brown_potential, mueller_brown_force
from alanine_dipeptide.plotting import RAMACHANDRAN_REGIONS
from Milestone_2.figures import (save, colored_path, PALETTE, X_RANGE, Y_RANGE, STRAIGHT_STYLE, MEP_STYLE, ENDPOINT_STYLE,
                                 TRANSITION_STYLE, A, B, N_POINTS, N_ITER, NUM_NODES, MODEL_IS_SCORE_BASED)
from pml_model.data import HDF5Dataset
from pml_model.model import Model
from pml_model.vp import VP
from simulation.langevin import load_trajectory
from Milestone_2.geodesic import compute_geodesic, transition_path, curve_energy
from AnalyticDenoiser import AnalyticDenoiser
from vp_linear import VPLogSNRLinear, beta_t_from_log_snr
from metrics import BINS, boltzmann_quadrature, reference_density, learned_energy


def halo(lw):  # white outline as in Milestone_2/figures.py
    return [pe.Stroke(linewidth=lw, foreground="white"), pe.Normal()]


LEGEND_STYLE = dict(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", handlelength=1.4,
                    fontsize=5, borderpad=0.3, labelspacing=0.2)          # as in plot_geodesic_data_space
REFERENCE_COLOR = PALETTE[4]                                              # analytic geodesic in all figures
REFERENCE_STYLE = dict(color=REFERENCE_COLOR, lw=0.9, ls=(0, (3, 1.5)), zorder=7)
RUN_COLORS = [PALETTE[2], PALETTE[0], PALETTE[6], PALETTE[9], PALETTE[3], PALETTE[1]]
# Figure 3: sampled paths white and translucent, straight line black dashed (white is taken by the paths)
PATH_STYLE = {**TRANSITION_STYLE, "color": "white", "lw": 0.35, "alpha": 0.45, "zorder": 4, "rasterized": True}
PATH_STRAIGHT_STYLE = {**STRAIGHT_STYLE, "color": "black"}
PATH_LEGEND_HANDLE = Line2D([], [], color="white", lw=1.0, path_effects=[pe.Stroke(linewidth=1.8, foreground=PALETTE[9]), pe.Normal()])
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
    energy_fn: callable                # NumPy (M, 2) -> (M,) in kT, and its gradient (string method)
    grad_fn: callable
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
        _add_mb_stationary_style(ax, np.asarray(metadata["minima"], float), np.asarray(metadata["saddles"], float))

    return System("Müller–Brown", X[:, 0].numpy(), Y[0].numpy(), vu.relative_free_energy(density),
                  energy_fn=lambda p: (mueller_brown_potential(as_tensor(p)).numpy() - u_min) / kT,
                  grad_fn=lambda p: -mueller_brown_force(as_tensor(p)).numpy() / kT,
                  decorate=decorate, vmax=mbp.ENERGY_MAX, colorbar_ticks=MB_ENERGY_TICKS, kT=kT, energy_offset=u_min)


def alanine_system(angles, bins=60, smooth=1.0, cap=None):
    """Colour = histogram free energy as in visualize_alanine_dipeptide; paths use the periodically smoothed
    histogram, capped at `cap` kT. angles: (n, 2) dihedrals in radians."""
    counts, edges, _ = np.histogram2d(*wrap_angles(angles).T, bins=bins, range=[[-np.pi, np.pi]] * 2)
    centres, h = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    cap = vu.ENERGY_MAX + 4.0 if cap is None else cap
    free = np.minimum(np.ma.filled(vu.relative_free_energy(gaussian_filter(counts, smooth, mode="wrap")), cap), cap)
    axis = np.concatenate([[centres[0] - h], centres, [centres[-1] + h]])      # one wrapped cell on every side
    interp = lambda v: RegularGridInterpolator((axis, axis), np.pad(v, 1, mode="wrap"))
    f, gx, gy = interp(free), *(interp((np.roll(free, -1, k) - np.roll(free, 1, k)) / (2 * h)) for k in (0, 1))

    def decorate(ax):
        ax.contour(centres, centres, np.minimum(free, vu.ENERGY_MAX).T, levels=8, colors="k", linewidths=0.4, alpha=0.4)
        for label, center in RAMACHANDRAN_REGIONS.items():
            ax.text(*np.deg2rad(center), REGION_LABELS.get(label, label), ha="center", va="center", fontsize=6.5,
                    path_effects=halo(1.5), zorder=10)

    return System("Alanine dipeptide", centres, centres, vu.relative_free_energy(counts / (counts.sum() * h ** 2)),
                  energy_fn=lambda p: f(wrap_angles(p)),
                  grad_fn=lambda p: np.stack([gx(wrap_angles(p)), gy(wrap_angles(p))], 1),
                  decorate=decorate, vmax=vu.ENERGY_MAX, colorbar_ticks=(0, 2, 4, 6, 8), periodic=True,
                  labels=(r"$\varphi$", r"$\psi$"), axis_ticks=PI_TICKS)


# Geometry, MEP and errors
def geodesic_dict(z, noise_schedule_fn, label, energies=None):
    """torch geodesic z = (x, y, t) from compute_geodesic -> dict(xy, t, lam = log(alpha^2 / sigma^2), label, energy)."""
    z = torch.as_tensor(z).detach()
    alpha, sigma = (np.asarray(v.detach().numpy(), dtype=np.float64).reshape(-1) for v in noise_schedule_fn(z[:, 2:]))
    return dict(xy=z[:, :2].numpy().astype(np.float64), t=z[:, 2].numpy().astype(np.float64),
                lam=2 * np.log(alpha / sigma), label=label, energy=None if energies is None else float(energies[-1]))


def wrap_angles(points):
    """Map angles to [-pi, pi)."""
    return (np.asarray(points, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def displacement(a, b, periodic):
    """b - a, shortest image on the torus if periodic."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    return wrap_angles(d) if periodic else d


def plot_coords(system, xy, extra=None):
    """Path in the plotting box; NaN rows where a periodic path jumps across the boundary."""
    xy = system.wrap(xy)
    cols = xy if extra is None else np.column_stack([xy, extra])
    if not system.periodic:
        return cols
    return np.insert(cols, np.where(np.abs(np.diff(xy, axis=0)).max(1) > np.pi)[0] + 1, np.nan, axis=0)


def resample_path(xy, n):
    """n points equally spaced in arc length (xy continuous, i.e. unwrapped)."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, xy[:, k]) for k in range(2)])


def string_method_mep(system, a, b, n_images=64, n_iter=4000, max_step=5e-3, via=None):
    """Simplified string method (E et al. 2007) where no saddles are known; `via` picks the channel. Returns the
    (unwrapped) path and the index of its highest image (saddle estimate)."""
    anchors = [a, *(via or []), b]
    steps = [displacement(p, q, system.periodic) for p, q in zip(anchors[:-1], anchors[1:])]
    string = resample_path(np.asarray(a, float) + np.cumsum([np.zeros(2), *steps], axis=0), n_images)
    for _ in range(n_iter):
        grad = system.grad_fn(string[1:-1])
        inner = string[1:-1] - grad * (max_step / max(np.abs(grad).max(), 1e-12))   # bounded step
        string = resample_path(np.vstack([string[:1], inner, string[-1:]]), n_images)
    return string, int(np.argmax(system.energy_fn(string)))


def free_energy_error_along(model, geo, vp, source=None, bins=BINS):
    """dF(s) = log p_t(x_s) - log q_theta,t(x_s) in kT at the geodesic points, both densities normalized on the
    Milestone-1 grid (metrics.py). dF > 0: learned landscape too high there, dF < 0: too low."""
    source = boltzmann_quadrature() if source is None else source
    x, y = ((e[1:] + e[:-1]) / 2 for e in (np.linspace(*r, bins + 1) for r in (X_RANGE, Y_RANGE)))   # as in energy_metrics
    errors = []
    for (px, py), t in zip(geo["xy"], geo["t"]):
        px, py, t = np.array([px]), np.array([py]), float(t)
        log_p = -reference_density(px, py, *source[:4], t, vp)[1].item() - logsumexp(-reference_density(x, y, *source[:4], t, vp)[1])
        log_q = -learned_energy(model, px, py, t).item() - logsumexp(-learned_energy(model, x, y, t))
        errors.append(log_p - log_q)
    return np.array(errors)


def numpy_x0_hat(fn):
    """torch fn(x (N, 2), lam (N,)) -> x0_hat  ==>  NumPy callable (x_t, lam) for denoiser_error_curve."""
    def wrapped(x_t, lam):
        x = torch.as_tensor(np.asarray(x_t), dtype=torch.float32)
        with torch.enable_grad():                                         # the energy-based score needs input gradients
            return fn(x, torch.full((len(x),), float(lam))).detach().numpy().astype(np.float64)
    return wrapped


def denoiser_error_curve(model_x0_hat, reference_x0_hat, data, lams, n_points=300, seed=0):
    """10 / 50 / 90 % quantiles of ||x0_hat_model - x0_hat_reference|| at x_t = alpha x0 + sigma eps, per lam."""
    rng = np.random.default_rng(seed)
    x0 = np.asarray(data, dtype=np.float64)[rng.choice(len(data), n_points, replace=False)]
    q = []
    for lam in lams:
        x_t = np.sqrt(expit(lam)) * x0 + np.sqrt(expit(-lam)) * rng.standard_normal(x0.shape)
        q.append(np.quantile(np.linalg.norm(model_x0_hat(x_t, lam) - reference_x0_hat(x_t, lam), axis=1), [0.1, 0.5, 0.9]))
    lo, median, hi = np.array(q).T
    return dict(lam=np.asarray(lams, dtype=float), lo=lo, median=median, hi=hi)


def geodesic_summary(geo):
    """Highest noise level along the geodesic and where it is reached."""
    i = int(np.argmin(geo["lam"]))
    return dict(label=geo.get("label", ""), energy=geo.get("energy"), lam_min=float(geo["lam"][i]),
                sigma_over_alpha=float(np.exp(-geo["lam"][i] / 2)), s_top=i / (len(geo["lam"]) - 1), x_top=geo["xy"][i].tolist())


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
        c[(c[:, 0] < x0) | (c[:, 0] > x1) | (c[:, 1] < y0) | (c[:, 1] > y1)] = np.nan     # 3D axes do not clip
        ax.plot(c[:, 0], c[:, 1], np.full(len(c), lam_floor), color="white", lw=0.6, ls="--", zorder=1)   # shadow
        if k == 0:
            colored_path(ax, c, linewidths=1.6, zorder=2)
        else:
            ax.plot(c[:, 0], c[:, 1], c[:, 2], **{**REFERENCE_STYLE, "lw": 0.8, "zorder": 2})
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
    ax.set_zlabel(LAMBDA_LABEL, labelpad=-6)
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
        save(fig, output)
    return fig


# Figures
def plot_geodesic_overview(rows, output=None, row_height=vu.FIGURE_HEIGHT):
    """Figure 1. rows: dicts with system, geodesic and optional reference, straight, mep; one subfigure per row,
    so every row gets its own panel headings and colorbar."""
    fig = vu.new_figure(height=row_height * len(rows))
    letters = iter("ABCDEFGH")
    for subfig, row in zip(np.atleast_1d(fig.subfigures(len(rows), 1, hspace=0.02)), rows):
        system = row["system"]
        ax3d = subfig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
        draw_geodesic_spacetime(ax3d, system, [g for g in (row["geodesic"], row.get("reference")) if g is not None])
        ax = subfig.add_subplot(1, 2, 2)
        image = draw_geodesic_data_space(ax, system, row["geodesic"], row.get("straight"), row.get("mep"),
                                         row.get("reference"), legend=row is rows[0])
        vu.add_energy_colorbar(subfig, image, ax, extend="max", ticks=system.colorbar_ticks)
        vu.add_panel_headings(subfig, [f"{next(letters)}  {system.name}: spacetime", f"{next(letters)}  {system.name}: data space"])
    return finish(fig, None, output)


def plot_geodesic_runs(system, runs, reference=None, error_curve=None, mep=None, output=None, height=vu.FIGURE_HEIGHT):
    """Figure 2. A: runs (different start points) and the analytic geodesic in data space; B: noise profile lam(s),
    legend with final energies; C (optional): denoiser error over lam from denoiser_error_curve."""
    curves = [(g, g.get("color", RUN_COLORS[k % len(RUN_COLORS)]), 1.0, g.get("label", f"run {k + 1}")) for k, g in enumerate(runs)]
    if reference is not None:
        curves.append((reference, REFERENCE_COLOR, 1.4, reference.get("label", "analytic")))
    fig = vu.new_figure(height=height)
    axes = fig.subplots(1, 2 if error_curve is None else 3)
    draw_landscape(axes[0], system)
    if mep is not None:
        draw_path(axes[0], system, mep, **MEP_STYLE)
    for geo, color, lw, label in curves:
        draw_path(axes[0], system, geo["xy"], color=color, lw=lw, zorder=7, path_effects=halo(lw + 0.8))
        draw_endpoints(axes[0], system, geo["xy"], mfc=color, ms=2.5)
        energy = "" if geo.get("energy") is None else f" ($E$={geo['energy']:.1f})"
        axes[1].plot(np.linspace(0, 1, len(geo["lam"])), geo["lam"], color=color, lw=lw, label=label + energy)
    axes[1].invert_yaxis()                                             # up = more noise, as in the 3D panels
    axes[1].set(xlabel=S_LABEL, ylabel=LAMBDA_LABEL, xlim=(0, 1))
    axes[1].legend(loc="best", fontsize=4.5, frameon=False, handlelength=1.2, labelspacing=0.15)
    titles = ["A  Geodesics", "B  Noise profile"]
    if error_curve is not None:
        axes[2].plot(error_curve["lam"], error_curve["median"], color=REFERENCE_COLOR, lw=1.0, label="median")
        axes[2].fill_between(error_curve["lam"], error_curve["lo"], error_curve["hi"], color=REFERENCE_COLOR, alpha=0.25, lw=0, label="10–90 %")
        axes[2].set_yscale("log")
        axes[2].invert_xaxis()                                         # left clean, right noisy
        axes[2].set(xlabel=LAMBDA_LABEL, ylabel=r"$\|\hat x_0^{\theta}-\hat x_0^{\mathrm{analytic}}\|$")
        axes[2].legend(fontsize=5, frameon=False, handlelength=1.4)
        titles.append("C  Denoiser error")
    return finish(fig, titles, output)


def plot_transition_paths(rows, output=None, height=vu.FIGURE_HEIGHT, stride=8, max_paths_drawn=20):
    """Figure 3. rows: dicts with system, straight, mep, paths. Sampled paths thin and translucent white (rasterized),
    straight line black dashed, MEP in its project style; numbers via path_statistics / latex_row."""
    fig = vu.new_figure(height=height)
    axes = np.atleast_1d(fig.subplots(1, len(rows)))
    for ax, row in zip(axes, rows):
        image = draw_landscape(ax, row["system"])
        for p in np.asarray(row["paths"])[:max_paths_drawn]:
            draw_path(ax, row["system"], p[::stride], **PATH_STYLE)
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


if __name__ == "__main__":
    LOG_SNR_ENDPOINTS = 4.0          # endpoints at log SNR = 4 (sigma/alpha ≈ 0.135), as in the paper
    N_RUNS, START_STD = 4, 0.08      # extra Müller–Brown runs with start points scattered around minimum A
    N_PATHS, STEPS_PER_POINT, DT = 10, 128, 4e-4
    ERROR_LAMS = np.linspace(-2, 7, 12)
    ALDP_A = np.deg2rad(RAMACHANDRAN_REGIONS["C5"])                  # alanine endpoints: C5 -> alpha_L
    ALDP_B = np.deg2rad(RAMACHANDRAN_REGIONS[r"$\alpha_L$"])

    root = Path(__file__).resolve().parents[1]
    data_dir, figure_dir = root / "data" / "mueller_brown", root / "results" / "figures"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # ---------------- Müller–Brown ----------------
    vp = VP()
    model = Model(dim=2, hidden_dim=92, n_layers=3)
    model.load_state_dict(torch.load(data_dir / "model.pt", map_location="cpu", weights_only=True))
    _, config, _, _, _ = load_trajectory(data_dir / "traj0.h5")
    mep_mb, stationary = minimum_energy_path()
    mep_mb = mep_mb.numpy()
    mb = mueller_brown_system(config.kT, stationary)
    straight_mb = np.linspace(A, B, N_POINTS)
    t_min = beta_t_from_log_snr(torch.tensor(LOG_SNR_ENDPOINTS)).item()   # ≈ 0.038 for the linear-beta schedule # TODO hier nochmal schauen

    def mb_geodesic(denoiser, start, label, score_based):
        z_a, z_b = torch.tensor([*start, t_min], dtype=torch.float32), torch.tensor([*B, t_min], dtype=torch.float32)
        z, energies = compute_geodesic(denoiser, vp.noise_schedule, z_a, z_b, n_points=N_POINTS, n_iter=N_ITER, num_nodes=NUM_NODES, model_is_score_based=score_based)
        return z, geodesic_dict(z, vp.noise_schedule, label, energies)

    z_learned, learned = mb_geodesic(model, A, "Geodesic (learned)", MODEL_IS_SCORE_BASED)
    analytic_model = AnalyticDenoiser(config.kT, vp.noise_schedule, grid_to_points(*make_grid(X_RANGE, Y_RANGE, 100)))
    z_analytic, analytic = mb_geodesic(analytic_model, A, "Geodesic (analytic)", False)
    runs = [dict(learned, label="run 1")]
    for k in range(N_RUNS):
        start = np.asarray(A) + rng.normal(0, START_STD, 2)
        runs.append(mb_geodesic(model, start, f"run {k + 2}", MODEL_IS_SCORE_BASED)[1])

    paths_mb = transition_path(z_learned, mueller_brown_potential, vp.noise_schedule, n_paths=N_PATHS, steps_per_point=STEPS_PER_POINT, dt=DT, kT=config.kT)

    # free-energy error of the learned landscape along the learned geodesic (PMF metric of Milestone 1)
    error_learned = free_energy_error_along(model, learned, vp, boltzmann_quadrature())
    # quality of the learned geodesic: its energy under the analytic metric vs. the analytic geodesic
    energy_learned_curve = curve_energy(analytic_model, vp.noise_schedule, z_learned.clone()).item()
    energy_analytic_curve = curve_energy(analytic_model, vp.noise_schedule, z_analytic.clone()).item()

    # TODO warum hier nochmal ein zweiter denoiser auf feinerem grid, einfach beides mit feinem grid machen, einfacher für report
    # denoiser error: learned vs. exact denoiser (fine grid: spacing << sigma/alpha ≈ 0.03 at lam = 7)
    # fine_analytic = AnalyticDenoiser(config.kT, vp.noise_schedule, grid_to_points(*make_grid(X_RANGE, Y_RANGE, 300)))

    def mb_learned_x0(x, lam):
        t = beta_t_from_log_snr(lam)
        alpha, sigma = vp.noise_schedule(t)
        return (x + sigma[:, None] ** 2 * model(x, t, create_graph=False)) / alpha[:, None]

    dataset = HDF5Dataset(data_dir / "traj0.h5")
    mb_samples = np.stack([dataset[int(i)].numpy() for i in rng.choice(len(dataset), 2000, replace=False)])
    dataset.close()
    # error_mb = denoiser_error_curve(numpy_x0_hat(mb_learned_x0), numpy_x0_hat(lambda x, lam: analytic_model(x, beta_t_from_log_snr(lam))), mb_samples, ERROR_LAMS)
    error_mb = denoiser_error_curve(numpy_x0_hat(mb_learned_x0), numpy_x0_hat(lambda x, lam: fine_analytic(x, beta_t_from_log_snr(lam))), mb_samples, ERROR_LAMS)

    # ---------------- Alanine dipeptide ----------------
    _, angles = None # TODO: replace by actual data
    aldp = None # TODO: replace by actual model
    ls = VPLogSNRLinear()
    t_min_aldp = ls.t_from_log_snr(torch.tensor(LOG_SNR_ENDPOINTS)).item()   # 0.3
    denoiser = None # TODO: replace by the trained denoiser
    z_a, z_b = torch.tensor([*ALDP_A, t_min_aldp], dtype=torch.float32), torch.tensor([*ALDP_B, t_min_aldp], dtype=torch.float32)

    z_aldp, energies_aldp = compute_geodesic(denoiser, ls.noise_schedule, z_a, z_b, n_points=N_POINTS, n_iter=N_ITER, num_nodes=NUM_NODES, model_is_score_based=False)
    geo_aldp = geodesic_dict(z_aldp, ls.noise_schedule, "Geodesic (learned)", energies_aldp)
    mep_aldp, i_saddle = string_method_mep(aldp, ALDP_A, ALDP_B)
    straight_aldp = ALDP_A + np.linspace(0, 1, N_POINTS)[:, None] * displacement(ALDP_A, ALDP_B, True)
    paths_aldp = transition_path(z_aldp, aldp, ls.noise_schedule, n_paths=N_PATHS, steps_per_point=STEPS_PER_POINT, dt=DT, kT=1.0)   # energy is already in kT

    # ---------------- Figures ----------------
    plot_geodesic_overview([
        dict(system=mb, geodesic=learned, reference=analytic, straight=straight_mb, mep=mep_mb),
        dict(system=aldp, geodesic=geo_aldp, straight=straight_aldp, mep=mep_aldp)],
        figure_dir / "fig1_geodesics")
    plot_geodesic_runs(mb, runs, reference=dict(analytic, label="analytic"), error_curve=error_mb, mep=mep_mb, output=figure_dir / "fig2_runs")
    plot_transition_paths([
        dict(system=mb, straight=straight_mb, mep=mep_mb, paths=paths_mb),
        dict(system=aldp, straight=straight_aldp, mep=mep_aldp, paths=paths_aldp)],
        figure_dir / "fig3_transition_paths")
    plot_geodesic_errors(learned, error_learned, reference=analytic, output=figure_dir / "fig4_geodesic_errors")

    # ---------------- Numbers for the text ----------------
    for geo in [learned, analytic, *runs[1:], geo_aldp]:
        print(geodesic_summary(geo))
    print(f"|dF| along the learned geodesic: mean {np.mean(np.abs(error_learned)):.3f} kT, max {np.max(np.abs(error_learned)):.3f} kT")
    print(f"analytic metric: E(learned curve) = {energy_learned_curve:.2f}, E(analytic geodesic) = {energy_analytic_curve:.2f}, "
          f"excess {100 * (energy_learned_curve / energy_analytic_curve - 1):.1f} %")
    saddle_mb = mep_mb[int(np.argmax(mb.energy_fn(mep_mb)))]
    print(latex_row("Müller–Brown", path_statistics(mb, straight_mb, mep_mb, paths_mb, saddle_mb), mb))
    print(latex_row("Alanine dipeptide", path_statistics(aldp, straight_aldp, mep_aldp, paths_aldp, mep_aldp[i_saddle]), aldp))
