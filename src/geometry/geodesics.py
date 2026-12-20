"""Spacetime geodesics, ablations, and transition paths for Müller–Brown and alanine dipeptide (ala2).

compute() runs everything that needs the models and stores the results in geodesics.pt; the report figures are made
from that file (plotting.geodesics), so they can be re-plotted without recomputing.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ala2.data import load_energy_grid, periodic_energy_spline
from ala2.plotting import VACUUM_STATE_CENTERS
from ala2.potential import EnergyMLP, RT_300K
from diffusion.denoiser import load_denoiser, mod_pi
from diffusion.energy_model import load_energy_model
from diffusion.schedules import VP, VPLogSNRLinear
from geometry.reference import AnalyticDenoiser
from geometry.spacetime import ScoreDenoiser, compute_geodesic, curve_energy
from geometry.transition_paths import string_method_mep, transition_path, wrap_angles
from mueller_brown.analysis import grid_to_points, make_grid, minimum_energy_path
from mueller_brown.potential import MB_MINIMA, X_RANGE, Y_RANGE, mueller_brown_potential
from simulation.baoab import load_trajectory


@dataclass(frozen=True)
class Settings:
    log_snr_endpoints: float = 4.0    # endpoints at log SNR = 4 (sigma/alpha ≈ 0.135), as in the paper
    n_points: int = 128               # points along the curve
    n_iter: int = 1000                # Adam steps per geodesic
    n_controls: int = 10              # spline nodes incl. endpoints (paper: 10)
    analytic_grid: int = 60           # number of bins along one axis
    n_runs: int = 4                   # extra runs with endpoints scattered around the minima
    start_std: float = 0.08           # endpoint perturbation std on Müller–Brown
    n_paths: int = 10                 # transition paths per geodesic (Algorithm 1)
    steps_per_point: int = 128        # Langevin steps per geodesic point for transition paths
    dt: float = 4e-4                  # Langevin step
    string_iter: int = 4000           # string-method iterations for the alanine MEP
    start_std_alanine: float = 0.17   # rad; same share of the box (2 pi) as start_std of the Müller–Brown box (2.9)
    ablation_points: tuple = (32, 64, 128, 256, 512)  # curve points N for the ablation (spline nodes fixed)
    ablation_log_snr: tuple = (0.0, 3.0, 4.0, 5.0, 8.0)  # endpoint log SNR for the ablation
    ablation_inits: int = 5           # random initialisations of the spline weights
    ablation_init_std: float = 0.5    # std of the random spline weights in (x, logit t)


SETTINGS = Settings()


def curve_dict(points, vp, label, energy, t_min=None):
    """Geodesic points (N, 3) -> dict(xy, t, lam = log SNR, label, energy) used by all plots."""
    points = torch.as_tensor(points).detach()
    result = dict(
        xy=points[:, :2].numpy().astype(np.float64),
        t=points[:, 2].numpy().astype(np.float64),
        lam=vp.log_snr(points[:, 2].double()).numpy(),
        label=label,
        energy=energy,
    )
    if t_min is not None:
        result["t_min"] = t_min
    return result


def geodesic(denoiser, start, end, vp, t_min, settings, label, *, desc=None, init_std=0.0, seed=None):
    z_a = torch.tensor([*start, t_min], dtype=torch.float32)
    z_b = torch.tensor([*end, t_min], dtype=torch.float32)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    result = compute_geodesic(
        denoiser, z_a, z_b, settings.n_points, settings.n_iter,
        vp=vp, n_controls=settings.n_controls, desc=desc, init_std=init_std, generator=generator,
    )
    return result.points, curve_dict(result.points, vp, label, result.energies[result.best_iteration], t_min=t_min)


def ablation(denoiser, vp, a, b, default, runs, settings, name):
    """Ablation of one system. ``default`` is the main geodesic; ``runs`` includes scattered-endpoint runs."""
    def summary(c):
        return dict(energy=float(c["energy"]), lam_min=float(np.min(c["lam"])), t_min=c.get("t_min"))

    def spread(curves):
        energies = np.array([c["energy"] for c in curves])
        lam_mins = np.array([np.min(c["lam"]) for c in curves])
        return dict(
            energy_mean=float(energies.mean()),
            energy_std=float(energies.std()),
            lam_min_mean=float(lam_mins.mean()),
            lam_min_std=float(lam_mins.std()),
            n=len(curves),
            deviation_x=max(float(np.linalg.norm(c["xy"] - default["xy"], axis=1).max()) for c in curves),
            deviation_lam=max(float(np.abs(c["lam"] - default["lam"]).max()) for c in curves),
        )

    def run_variant(variant_settings, desc, init_std=0.0, seed=0):
        t_min = vp.t_from_log_snr(variant_settings.log_snr_endpoints).item()
        return geodesic(denoiser, a, b, vp, t_min, variant_settings, desc, desc=desc, init_std=init_std, seed=seed)[1]

    points = {
        n: default if n == settings.n_points else run_variant(replace(settings, n_points=n), f"{name}: N = {n}")
        for n in settings.ablation_points
    }
    log_snr = {
        lam: default if lam == settings.log_snr_endpoints else run_variant(replace(settings, log_snr_endpoints=lam), f"{name}: lambda_end = {lam:g}")
        for lam in settings.ablation_log_snr
    }
    inits = [
        run_variant(settings, f"{name}: random init {k}/{settings.ablation_inits}", settings.ablation_init_std, seed=k)
        for k in range(1, settings.ablation_inits + 1)
    ]
    return dict(
        points={n: summary(c) for n, c in points.items()},
        log_snr={lam: summary(c) for lam, c in log_snr.items()},
        default=summary(default),
        init=spread(inits),
        start=spread(runs[1:]),
    )


def ablation_table(results, settings):
    """LaTeX table of the ablation; results: {system name: result of ablation()}; two columns (E, lambda_min) per system."""
    names, k = list(results), 1 + 2 * len(results)
    values = list(results.values())

    def cells(rows):
        return " & ".join(f"{r['energy']:.2f} & {r['lam_min']:.2f}" for r in rows)

    def spread(key):
        return " & ".join(
            rf"${r[key]['energy_mean']:.2f} \pm {r[key]['energy_std']:.2f}$ & "
            rf"${r[key]['lam_min_mean']:.2f} \pm {r[key]['lam_min_std']:.2f}$"
            for r in values
        )

    def deviation(key):
        return " & ".join(f"{r[key]['deviation_x']:.3f} & {r[key]['deviation_lam']:.3f}" for r in values)

    def group(title):
        return [r"\midrule", rf"\multicolumn{{{k}}}{{l}}{{\textit{{{title}}}}} \\"]

    lines = [
        r"\begin{tabular}{l" + "cc" * len(names) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(names))),
        "Setting" + r" & $E$ & $\lambda_{\min}$" * len(names) + r" \\",
    ]
    lines += group("Curve points $N$")
    for n in settings.ablation_points:
        mark = " (default)" if n == settings.n_points else ""
        lines.append(f"$N = {n}${mark} & {cells([r['points'][n] for r in values])} \\\\")
    lines += group(r"Endpoint noise level $\lambda_{\mathrm{end}}$ ($t_{\min}$ per system)")
    for lam in settings.ablation_log_snr:
        mark = ", default" if lam == settings.log_snr_endpoints else ""
        t = " / ".join(f"{r['log_snr'][lam]['t_min']:.3f}" for r in values)
        lines.append(rf"$\lambda_{{\mathrm{{end}}}} = {lam:g}$ ({t}{mark}) & {cells([r['log_snr'][lam] for r in values])} \\")
    lines += group("Initialisation of the spline weights")
    lines += [
        f"Zero (default) & {cells([r['default'] for r in values])} \\\\",
        rf"Random ($\sigma = {settings.ablation_init_std:g}$, {settings.ablation_inits} seeds) & {spread('init')} \\",
        rf"Max.\ deviation ($\lVert \Delta x \rVert$, $\lvert \Delta\lambda \rvert$) & {deviation('init')} \\",
    ]
    lines += group("Start point scattered around the first minimum")
    lines += [
        rf"{settings.n_runs} runs ($\sigma = {settings.start_std:g}$ / ${settings.start_std_alanine:g}$\,rad) & {spread('start')} \\",
        rf"Max.\ deviation ($\lVert \Delta x \rVert$, $\lvert \Delta\lambda \rvert$) & {deviation('start')} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


def write_ablation_table(results, output, settings=SETTINGS):
    """Write output / ablation.tex from the results of compute() (also when they are loaded from geodesics.pt)."""
    table = ablation_table({"Müller–Brown": results["mueller_brown"]["ablation"],
                            "Alanine dipeptide": results["ala2"]["ablation"]}, settings)
    path = Path(output) / "ablation.tex"
    path.write_text(table + "\n")
    print(table)
    print(f"Saved {path}")


def mueller_brown(data_dir, settings):
    """Learned and analytic geodesics, runs from scattered starts and transition paths."""
    vp = VP()
    model = load_energy_model(Path(data_dir) / "model.pt").requires_grad_(False)
    kT = load_trajectory(Path(data_dir) / "traj0.h5")[1].kT
    learned_denoiser = ScoreDenoiser(model, vp)
    analytic_denoiser = AnalyticDenoiser(kT, grid_to_points(*make_grid(X_RANGE, Y_RANGE, settings.analytic_grid)))
    a, b = MB_MINIMA[0].tolist(), MB_MINIMA[1].tolist()
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()                     # ≈ 0.038

    z_learned, learned = geodesic(learned_denoiser, a, b, vp, t_min, settings, "Geodesic (learned)", desc="Geodesic Müller Brown (learned)")
    _, analytic = geodesic(analytic_denoiser, a, b, vp, t_min, settings, "Geodesic (analytic)", desc="Geodesic Müller Brown (analytic)")
    rng = np.random.default_rng(0)
    runs = [dict(learned, label="run 1")]
    for k in range(settings.n_runs):
        start = (np.asarray(a) + rng.normal(0, settings.start_std, 2)).tolist()
        end = (np.asarray(b) + rng.normal(0, settings.start_std, 2)).tolist()
        runs.append(geodesic(learned_denoiser, start, end, vp, t_min, settings, f"run {k + 2}")[1])

    ablation_results = ablation(learned_denoiser, vp, a, b, learned, runs, settings, "Müller–Brown")
    paths = transition_path(
        z_learned, mueller_brown_potential, settings.steps_per_point,
        vp=vp, n_paths=settings.n_paths, dt=settings.dt, kT=kT,
    )
    mep, stationary = minimum_energy_path()
    with torch.no_grad():                                         # quality of the learned curve under the analytic metric
        energy_learned_curve = float(curve_energy(analytic_denoiser, z_learned, vp))

    return dict(
        learned=learned, analytic=analytic, runs=runs, paths=paths,
        straight=np.linspace(a, b, settings.n_points), mep=mep.detach().numpy(),
        stationary={k: np.asarray(v, dtype=float) for k, v in stationary.items()},
        energy_learned_curve=energy_learned_curve, energy_analytic_curve=float(analytic["energy"]),
        kT=kT, ablation=ablation_results,
    )


def ala2(ala2_dir, settings, grid_path=None):
    """Geodesic of the trained denoiser and 89x89 analytic reference from C5 to C7ax, global MEP and transition paths."""
    vp = VPLogSNRLinear()
    ala2_dir = Path(ala2_dir)
    sigma_data = float(np.load(ala2_dir / "ala2_samples.npz")["train"].std(ddof=1))  # = train.std() in training
    denoiser = load_denoiser(ala2_dir / "denoiser_edm.pt", sigma_data=sigma_data).requires_grad_(False)
    energy = EnergyMLP()
    energy.load_state_dict(torch.load(ala2_dir / "energy.pt", map_location="cpu", weights_only=True))
    energy.eval().requires_grad_(False)
    a, b = (VACUUM_STATE_CENTERS[k].tolist() for k in (r"$C_5$", r"$C_{7\mathrm{ax}}$"))
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()                     # 0.3

    grid_file = Path(grid_path) if grid_path is not None else Path(__file__).resolve().parents[2] / "data/ala2/final_frame.dat"
    grid = load_energy_grid(grid_file)

    z, curve = geodesic(denoiser, a, b, vp, t_min, settings, "Geodesic (learned)", desc="Geodesic Alanine Dipeptide")

    def grid_potential(points):
        return grid.energies.double()

    analytic_denoiser = AnalyticDenoiser(RT_300K, grid.angles, potential_fn=grid_potential)
    z_analytic, analytic = geodesic(
        analytic_denoiser, a, b, vp, t_min, settings, "Geodesic (analytic)", desc="Geodesic Alanine Dipeptide (analytic)"
    )
    with torch.no_grad():
        energy_learned_curve = float(curve_energy(analytic_denoiser, z, vp))

    print(f"Alanine dipeptide: {settings.n_runs} extra runs from start points scattered around C5")
    rng = np.random.default_rng(1)
    runs = [dict(curve, label="run 1")]
    for k in range(settings.n_runs):
        start = (np.asarray(a) + rng.normal(0, settings.start_std_alanine, 2)).tolist()
        end = (np.asarray(b) + rng.normal(0, settings.start_std_alanine, 2)).tolist()
        runs.append(geodesic(denoiser, start, end, vp, t_min, settings, f"run {k + 2}")[1])

    ablation_results = ablation(denoiser, vp, a, b, curve, runs, settings, "Alanine dipeptide")

    def potential(x):
        return energy(mod_pi(x))  # surrogate is defined on [-pi, pi)^2, in kJ/mol

    paths = transition_path(
        z, potential, settings.steps_per_point,
        vp=vp, n_paths=settings.n_paths, dt=settings.dt, kT=RT_300K,
    )
    paths_analytic = transition_path(
        z_analytic, potential, settings.steps_per_point,
        vp=vp, n_paths=settings.n_paths, dt=settings.dt, kT=RT_300K,
    )

    spline = periodic_energy_spline(grid)

    def mep_energy(p):
        wrapped = wrap_angles(p)
        return spline.ev(wrapped[:, 0], wrapped[:, 1])

    def mep_grad(p):
        wrapped = wrap_angles(p)
        return np.column_stack([
            spline.ev(wrapped[:, 0], wrapped[:, 1], dx=1, dy=0),
            spline.ev(wrapped[:, 0], wrapped[:, 1], dx=0, dy=1),
        ])

    mep, i_saddle = string_method_mep(mep_energy, mep_grad, a, b, n_iter=settings.string_iter)
    straight = np.linspace(a, b, settings.n_points, dtype=np.float64)
    return dict(
        geodesic=curve, analytic=analytic, runs=runs, paths=paths, paths_analytic=paths_analytic, mep=mep,
        saddle=mep[i_saddle], straight=straight, ablation=ablation_results,
        energy_learned_curve=energy_learned_curve, energy_analytic_curve=float(analytic["energy"]),
    )


def compute(data_dir, ala2_dir, output, settings=SETTINGS, grid_path=None):
    """Run both systems and store everything in output / geodesics.pt."""
    torch.manual_seed(0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = dict(mueller_brown=mueller_brown(data_dir, settings), ala2=ala2(ala2_dir, settings, grid_path=grid_path), settings=settings.__dict__)
    torch.save(results, output / "geodesics.pt")
    mb = results["mueller_brown"]
    print(f"Saved {output / 'geodesics.pt'}")
    print(f"analytic metric: E(learned curve) = {mb['energy_learned_curve']:.2f}, E(analytic geodesic) = "
          f"{mb['energy_analytic_curve']:.2f}, excess {100 * (mb['energy_learned_curve'] / mb['energy_analytic_curve'] - 1):.1f} %")
    return results


def load(output):
    return torch.load(Path(output) / "geodesics.pt", weights_only=False)
