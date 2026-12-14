"""Milestone 2: spacetime geodesics and transition paths for Müller–Brown and alanine dipeptide.

compute() runs everything that needs the models and stores the results in geodesics.pt; the report figures are made
from that file (milestones.milestone2.report_figures), so they can be re-plotted without recomputing.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from alanine_dipeptide.plotting import VACUUM_STATE_CENTERS
from alanine_dipeptide.potential import EnergyMLP
from diffusion.denoiser import load_denoiser, mod_pi
from diffusion.energy_model import load_energy_model
from diffusion.schedules import VP, VPLogSNRLinear
from geometry.reference import AnalyticDenoiser
from geometry.spacetime import ScoreDenoiser, compute_geodesic, curve_energy
from geometry.transition_paths import displacement, string_method_mep, transition_path
from mueller_brown.analysis import grid_to_points, make_grid, minimum_energy_path
from mueller_brown.potential import MB_MINIMA, X_RANGE, Y_RANGE, mueller_brown_potential
from simulation.langevin import load_trajectory


@dataclass(frozen=True)
class Settings:
    log_snr_endpoints: float = 4.0    # endpoints at log SNR = 4 (sigma/alpha ≈ 0.135), as in the paper
    n_points: int = 128               # points along the curve
    n_iter: int = 1000                # Adam steps per geodesic
    n_controls: int = 10              # spline nodes incl. endpoints (paper: 10)
    analytic_grid: int = 60           # number of bins along one axis
    n_runs: int = 4                   # extra Müller–Brown runs with start points scattered around minimum A
    start_std: float = 0.08      # the std at which the different initializations are sampled around minimum A
    n_paths: int = 10                 # transition paths per geodesic (Algorithm 1)
    steps_per_point: int = 128        # Langevin steps per geodesic point for transition paths
    dt: float = 4e-4             # Langevin step
    string_iter: int = 4000           # string-method iterations for the alanine MEP
    start_std_alanine: float = 0.17   # rad; same share of the box (2 pi) as start_std of the Müller–Brown box (2.9)
    ablation_points: tuple = (32, 64, 128, 256, 512)  # curve points N for the ablation (spline nodes fixed)
    ablation_log_snr: tuple = (0.0, 3.0, 4.0, 5.0, 8.0)  # endpoint log SNR for the ablation
    ablation_inits: int = 5  # random initialisations of the spline weights
    ablation_init_std: float = 0.5  # std of the random spline weights in (x, logit t)

SETTINGS = Settings()



def curve_dict(points, vp, label, energy=None):
    """Geodesic points (N, 3) -> dict(xy, t, lam = log SNR, label, energy) used by all plots."""
    points = torch.as_tensor(points).detach()
    return dict(xy=points[:, :2].numpy().astype(np.float64), t=points[:, 2].numpy().astype(np.float64),
                lam=vp.log_snr(points[:, 2].double()).numpy(), label=label, energy=energy)


def geodesic(denoiser, start, end, vp, t_min, settings, label, desc=None):
    z_a = torch.tensor([*start, t_min], dtype=torch.float32)
    z_b = torch.tensor([*end, t_min], dtype=torch.float32)
    result = compute_geodesic(denoiser, z_a, z_b, settings.n_points, settings.n_iter, vp=vp, n_controls=settings.n_controls, desc=desc)
    return result.points, curve_dict(result.points, vp, label, result.energies[result.best_iteration])


def ablation_geodesic(denoiser, vp, a, b, settings, desc, init_std=0.0, seed=0):
    """One geodesic for the ablation: curve dict (xy, t, lam, energy) plus t_min of its endpoints."""
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()
    z_a, z_b = (torch.tensor([*p, t_min], dtype=torch.float32) for p in (a, b))
    result = compute_geodesic(denoiser, z_a, z_b, settings.n_points, settings.n_iter, vp=vp, n_controls=settings.n_controls, init_std=init_std, generator=torch.Generator().manual_seed(seed), desc=desc)
    return dict(curve_dict(result.points, vp, desc, result.energies[result.best_iteration]), t_min=t_min)


def ablation(denoiser, vp, a, b, default, runs, settings, name):
    """Ablation of one system. default: curve dict of the main geodesic (N, lambda_end, zero init of settings), reused in
    every group; runs: curve dicts of the geodesics from scattered start points (runs[0] is the main geodesic)."""
    def summary(c):
        return dict(energy=float(c["energy"]), lam_min=float(np.min(c["lam"])), t_min=c.get("t_min"))

    def spread(curves):                                           # mean ± std and largest deviation from the default
        energies, lam_mins = np.array([c["energy"] for c in curves]), np.array([np.min(c["lam"]) for c in curves])
        return dict(energy_mean=float(energies.mean()), energy_std=float(energies.std()),
                    lam_min_mean=float(lam_mins.mean()), lam_min_std=float(lam_mins.std()), n=len(curves),
                    deviation_x=max(float(np.linalg.norm(c["xy"] - default["xy"], axis=1).max()) for c in curves),
                    deviation_lam=max(float(np.abs(c["lam"] - default["lam"]).max()) for c in curves))

    points = {n: default if n == settings.n_points else
              ablation_geodesic(denoiser, vp, a, b, replace(settings, n_points=n), f"{name}: N = {n}")
              for n in settings.ablation_points}
    log_snr = {lam: default if lam == settings.log_snr_endpoints else
               ablation_geodesic(denoiser, vp, a, b, replace(settings, log_snr_endpoints=lam), f"{name}: lambda_end = {lam:g}")
               for lam in settings.ablation_log_snr}
    inits = [ablation_geodesic(denoiser, vp, a, b, settings, f"{name}: random init {k}/{settings.ablation_inits}",
                               settings.ablation_init_std, seed=k) for k in range(1, settings.ablation_inits + 1)]
    return dict(points={n: summary(c) for n, c in points.items()}, log_snr={lam: summary(c) for lam, c in log_snr.items()},
                default=summary(default), init=spread(inits), start=spread(runs[1:]))



def ablation_table(results, settings):
    """LaTeX table of the ablation; results: {system name: result of ablation()}; two columns (E, lambda_min) per system."""
    names, k = list(results), 1 + 2 * len(results)
    cells = lambda rows: " & ".join(f"{r['energy']:.2f} & {r['lam_min']:.2f}" for r in rows)
    spread = lambda key: " & ".join(rf"${r[key]['energy_mean']:.2f} \pm {r[key]['energy_std']:.2f}$ & "
                                    rf"${r[key]['lam_min_mean']:.2f} \pm {r[key]['lam_min_std']:.2f}$" for r in results.values())
    deviation = lambda key: " & ".join(f"{r[key]['deviation_x']:.3f} & {r[key]['deviation_lam']:.3f}" for r in results.values())
    group = lambda title: [r"\midrule", rf"\multicolumn{{{k}}}{{l}}{{\textit{{{title}}}}} \\"]
    lines = [r"\begin{tabular}{l" + "cc" * len(names) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(names))),
             "Setting" + r" & $E$ & $\lambda_{\min}$" * len(names) + r" \\"]
    lines += group("Curve points $N$")
    for n in settings.ablation_points:
        mark = " (default)" if n == settings.n_points else ""
        lines.append(f"$N = {n}${mark} & {cells([r['points'][n] for r in results.values()])} \\\\")
    lines += group(r"Endpoint noise level $\lambda_{\mathrm{end}}$ ($t_{\min}$ per system)")
    for lam in settings.ablation_log_snr:
        mark = ", default" if lam == settings.log_snr_endpoints else ""
        t = " / ".join(f"{r['log_snr'][lam]['t_min']:.3f}" for r in results.values())
        lines.append(rf"$\lambda_{{\mathrm{{end}}}} = {lam:g}$ ({t}{mark}) & {cells([r['log_snr'][lam] for r in results.values()])} \\")
    lines += group("Initialisation of the spline weights")
    lines += [f"Zero (default) & {cells([r['default'] for r in results.values()])} \\\\",
              rf"Random ($\sigma = {settings.ablation_init_std:g}$, {settings.ablation_inits} seeds) & {spread('init')} \\",
              rf"Max.\ deviation ($\lVert \Delta x \rVert$, $\lvert \Delta\lambda \rvert$) & {deviation('init')} \\"]
    lines += group("Start point scattered around the first minimum")
    lines += [rf"{settings.n_runs} runs ($\sigma = {settings.start_std:g}$ / ${settings.start_std_alanine:g}$\,rad) & {spread('start')} \\",
              rf"Max.\ deviation ($\lVert \Delta x \rVert$, $\lvert \Delta\lambda \rvert$) & {deviation('start')} \\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def write_ablation_table(results, output, settings=SETTINGS):
    """Write output / ablation.tex from the results of compute() (also when they are loaded from geodesics.pt)."""
    table = ablation_table({"Müller–Brown": results["mueller_brown"]["ablation"],
                            "Alanine dipeptide": results["alanine_dipeptide"]["ablation"]}, settings)
    path = Path(output) / "ablation.tex"
    path.write_text(table + "\n")
    print(table)
    print(f"Saved {path}")


def mueller_brown(data_dir, output, settings):
    """Learned and analytic geodesics, runs from scattered starts and transition paths."""
    vp = VP()
    model = load_energy_model(Path(data_dir) / "model.pt").requires_grad_(False)
    kT = load_trajectory(Path(data_dir) / "traj0.h5")[1].kT
    learned_denoiser = ScoreDenoiser(model, vp)
    analytic_denoiser = AnalyticDenoiser(kT, grid_to_points(*make_grid(X_RANGE, Y_RANGE, settings.analytic_grid)))
    a, b = MB_MINIMA[0].tolist(), MB_MINIMA[1].tolist()
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()                     # ≈ 0.038

    z_learned, learned = geodesic(learned_denoiser, a, b, vp, t_min, settings, "Geodesic (learned)", desc="Geodesic Müller Brown (learned)")
    z_analytic, analytic = geodesic(analytic_denoiser, a, b, vp, t_min, settings, "Geodesic (analytic)", desc="Geodesic Müller Brown (analytic)")
    rng = np.random.default_rng(0)
    runs = [dict(learned, label="run 1")]

    for k in range(settings.n_runs):
        start = (np.asarray(a) + rng.normal(0, settings.start_std, 2)).tolist()
        end = (np.asarray(b) + rng.normal(0, settings.start_std, 2)).tolist()
        runs.append(geodesic(learned_denoiser, start, end, vp, t_min, settings, f"run {k + 2}")[1])

    ablation_results = ablation(learned_denoiser, vp, a, b, dict(learned, t_min=t_min), runs, settings, "Müller–Brown")

    def analytic_energy(curve):                                   # energy under the analytic metric, comparable for all curves
        z = torch.as_tensor(np.column_stack([curve["xy"], curve["t"]]), dtype=torch.float32)
        return float(curve_energy(analytic_denoiser, z, vp))
    runs = [dict(run, energy_analytic=analytic_energy(run)) for run in runs]
    analytic["energy_analytic"] = analytic["energy"]             # already measured with the analytic denoiser

    paths = transition_path(z_learned, mueller_brown_potential, vp, settings.n_paths, settings.steps_per_point, settings.dt, kT)
    mep, stationary = minimum_energy_path()
    with torch.no_grad():                                         # quality of the learned curve under the analytic metric
        energy_learned_curve = float(curve_energy(analytic_denoiser, z_learned, vp))
        energy_analytic_curve = float(curve_energy(analytic_denoiser, z_analytic, vp))

    results = dict(
        learned=learned, analytic=analytic, runs=runs, paths=paths,
        straight=np.linspace(a, b, settings.n_points), mep=mep.detach().numpy(),
        stationary={k: np.asarray(v, dtype=float) for k, v in stationary.items() if k in ("minima", "saddles")},
        energy_learned_curve=energy_learned_curve, energy_analytic_curve=energy_analytic_curve, kT=kT,
        ablation=ablation_results)

    return results


def alanine_dipeptide(alanine_dir, settings):
    """Geodesic of the trained denoiser from C5 to C7ax, MEP of the energy surrogate and transition paths."""
    vp = VPLogSNRLinear()
    sigma_data = float(np.load(Path(alanine_dir) / "alanine_samples.npz")["train"].std(ddof=1))   # = train.std() in training
    denoiser = load_denoiser(Path(alanine_dir) / "denoiser_edm.pt", sigma_data=sigma_data).requires_grad_(False)
    energy = EnergyMLP()
    energy.load_state_dict(torch.load(Path(alanine_dir) / "energy.pt", map_location="cpu", weights_only=True))
    energy.eval().requires_grad_(False)
    a, b = (VACUUM_STATE_CENTERS[k].tolist() for k in (r"$C_5$", r"$C_{7\mathrm{ax}}$"))
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()                     # 0.3

    z, curve = geodesic(denoiser, a, b, vp, t_min, settings, "Geodesic (learned)", desc="Geodesic Alanine Dipeptide")
    print(f"Alanine dipeptide: {settings.n_runs} extra runs from start points scattered around C5")
    rng = np.random.default_rng(1)
    runs = [dict(curve, label="run 1")]
    for k in range(settings.n_runs):
        start = (np.asarray(a) + rng.normal(0, settings.start_std_alanine, 2)).tolist()
        end = (np.asarray(b) + rng.normal(0, settings.start_std_alanine, 2)).tolist()
        runs.append(geodesic(denoiser, start, end, vp, t_min, settings, f"run {k + 2}")[1])

    ablation_results = ablation(denoiser, vp, a, b, dict(curve, t_min=t_min), runs, settings, "Alanine dipeptide")

    potential = lambda x: energy(mod_pi(x))                       # surrogate is defined on [-pi, pi)^2, in kT
    kT = 2.4943387854  # kJ/mol at 300 K, as in alanine_metrics.txt
    paths = transition_path(z, potential, vp, settings.n_paths, settings.steps_per_point, settings.dt, kT=kT)

    def energy_np(p):
        with torch.no_grad():
            return potential(torch.as_tensor(p, dtype=torch.float32)).double().numpy()

    def grad_np(p):
        x = torch.as_tensor(p, dtype=torch.float32).requires_grad_(True)
        return torch.autograd.grad(potential(x).sum(), x)[0].double().numpy()

    mep, i_saddle = string_method_mep(energy_np, grad_np, a, b, periodic=True, n_iter=settings.string_iter)
    straight = np.asarray(a) + np.linspace(0, 1, settings.n_points)[:, None] * displacement(a, b, periodic=True)
    return dict(geodesic=curve, runs=runs, paths=paths, mep=mep, saddle=mep[i_saddle], straight=straight, ablation=ablation_results)


def compute(data_dir, alanine_dir, output, settings=SETTINGS):
    """Run both systems and store everything in output / geodesics.pt."""
    torch.manual_seed(0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = dict(mueller_brown=mueller_brown(data_dir, output, settings), alanine_dipeptide=alanine_dipeptide(alanine_dir, settings), settings=settings.__dict__)
    torch.save(results, output / "geodesics.pt")
    mb = results["mueller_brown"]
    print(f"Saved {output / 'geodesics.pt'}")
    print(f"analytic metric: E(learned curve) = {mb['energy_learned_curve']:.2f}, E(analytic geodesic) = "
          f"{mb['energy_analytic_curve']:.2f}, excess {100 * (mb['energy_learned_curve'] / mb['energy_analytic_curve'] - 1):.1f} %")
    return results


def load(output):
    return torch.load(Path(output) / "geodesics.pt", weights_only=False)
