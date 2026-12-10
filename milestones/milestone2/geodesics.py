"""Milestone 2: spacetime geodesics and transition paths for Müller–Brown and alanine dipeptide.

compute() runs everything that needs the models and stores the results in geodesics.pt; the report figures are made
from that file (milestones.milestone2.report_figures), so they can be re-plotted without recomputing.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from alanine_dipeptide.plotting import RAMACHANDRAN_REGIONS
from alanine_dipeptide.potential import EnergyMLP
from diffusion.denoiser import load_denoiser, mod_pi
from diffusion.energy_model import load_energy_model
from diffusion.schedules import VP, VPLogSNRLinear
from geometry.plotting import max_potential, plot_geodesic_data_space, plot_geodesic_spacetime, plot_transition_paths
from geometry.reference import AnalyticDenoiser
from geometry.spacetime import ScoreDenoiser, compute_geodesic, curve_energy, denoise_curve
from geometry.transition_paths import displacement, string_method_mep, transition_path
from mueller_brown.analysis import grid_to_points, make_grid, minimum_energy_path
from mueller_brown.metrics import free_energy_error_along
from mueller_brown.potential import MB_MINIMA, X_RANGE, Y_RANGE, mueller_brown_potential
from simulation.langevin import load_trajectory


@dataclass(frozen=True)
class Settings:
    log_snr_endpoints: float = 4.0    # endpoints at log SNR = 4 (sigma/alpha ≈ 0.135), as in the paper
    n_points: int = 128               # points along the curve
    n_iter: int = 1000                # Adam steps per geodesic
    n_controls: int = 10              # spline nodes incl. endpoints (paper: 10)
    analytic_grid: int = 100          # TODO: welchen impact hat das grid -> quadrature grid of the analytic Müller–Brown denoiser
    n_runs: int = 4                   # extra Müller–Brown runs with start points scattered around minimum A
    start_std: float = 0.08      # the std at which the different initializations are sampled around minimum A
    n_paths: int = 10                 # transition paths per geodesic (Algorithm 1)
    steps_per_point: int = 128        # Langevin steps per geodesic point
    dt: float = 4e-4             # Langevin step TODO: warum gilt das -> stable for dt * SNR(t_min) < 2
    string_iter: int = 4000           # string-method iterations for the alanine MEP
    start_std_alanine: float = 0.17   # rad; same share of the box (2 pi) as start_std of the Müller–Brown box (2.9) TODO was bedeutet das?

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


def mueller_brown(data_dir, output, settings):
    """Learned and analytic geodesics, runs from scattered starts, transition paths and errors along the geodesic."""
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
        runs.append(geodesic(learned_denoiser, start, b, vp, t_min, settings, f"run {k + 2}", desc=f"Geodesic Müller Brown (learned) run: {k+2}")[1])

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
        error_learned=free_energy_error_along(model, learned, vp),
        energy_learned_curve=energy_learned_curve, energy_analytic_curve=energy_analytic_curve, kT=kT)

    figures = Path(output) / "figures"
    for name, z in (("learned", z_learned), ("analytic", z_analytic)):
        plot_geodesic_spacetime(z.numpy(), results["stationary"], figures / f"mueller_brown_{name}_geodesic_spacetime")
        plot_transition_paths(results["straight"], results["mep"], paths, results["stationary"],
                              settings.steps_per_point, figures / f"mueller_brown_{name}_transition_paths")
    return results


def alanine_dipeptide(alanine_dir, settings):
    """Geodesic of the trained denoiser from C5 to alpha_L, MEP of the energy surrogate and transition paths."""
    vp = VPLogSNRLinear()
    denoiser = load_denoiser(Path(alanine_dir) / "denoiser.pt").requires_grad_(False)
    energy = EnergyMLP()
    energy.load_state_dict(torch.load(Path(alanine_dir) / "energy.pt", map_location="cpu", weights_only=True))
    energy.eval().requires_grad_(False)
    a, b = (np.deg2rad(RAMACHANDRAN_REGIONS[k]).tolist() for k in ("C5", r"$\alpha_L$"))
    t_min = vp.t_from_log_snr(settings.log_snr_endpoints).item()                     # 0.3

    z, curve = geodesic(denoiser, a, b, vp, t_min, settings, "Geodesic (learned)", desc="Geodesic Alanine Dipeptide")
    print(f"Alanine dipeptide: {settings.n_runs} extra runs from start points scattered around C5")
    rng = np.random.default_rng(1)
    runs = [dict(curve, label="run 1")]
    for k in range(settings.n_runs):
        start = (np.asarray(a) + rng.normal(0, settings.start_std_alanine, 2)).tolist()
        runs.append(geodesic(denoiser, start, b, vp, t_min, settings, f"run {k + 2}", desc=f"Geodesic Alanine Dipeptide run: {k+2}")[1])

    potential = lambda x: energy(mod_pi(x))                       # surrogate is defined on [-pi, pi)^2, in kT
    paths = transition_path(z, potential, vp, settings.n_paths, settings.steps_per_point, settings.dt, kT=1.0)

    def energy_np(p):
        with torch.no_grad():
            return potential(torch.as_tensor(p, dtype=torch.float32)).double().numpy()

    def grad_np(p):
        x = torch.as_tensor(p, dtype=torch.float32).requires_grad_(True)
        return torch.autograd.grad(potential(x).sum(), x)[0].double().numpy()

    mep, i_saddle = string_method_mep(energy_np, grad_np, a, b, periodic=True, n_iter=settings.string_iter)
    straight = np.asarray(a) + np.linspace(0, 1, settings.n_points)[:, None] * displacement(a, b, periodic=True)
    return dict(geodesic=curve, runs=runs, paths=paths, mep=mep, saddle=mep[i_saddle], straight=straight)

def compute(data_dir, alanine_dir, output, settings=SETTINGS):
    """Run both systems and store everything in output / geodesics.pt."""
    torch.manual_seed(0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = dict(mueller_brown=mueller_brown(data_dir, output, settings), alanine_dipeptide=alanine_dipeptide(alanine_dir, settings), settings=settings.__dict__)
    torch.save(results, output / "geodesics.pt")
    mb = results["mueller_brown"]
    print(f"Saved {output / 'geodesics.pt'}")
    print(f"max U: straight line {max_potential(mb['straight']):.2f}, MEP (barrier) {max_potential(mb['mep']):.2f}")
    print(f"analytic metric: E(learned curve) = {mb['energy_learned_curve']:.2f}, E(analytic geodesic) = "
          f"{mb['energy_analytic_curve']:.2f}, excess {100 * (mb['energy_learned_curve'] / mb['energy_analytic_curve'] - 1):.1f} %")
    return results


def load(output):
    return torch.load(Path(output) / "geodesics.pt", weights_only=False)
