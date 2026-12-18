import urllib.request
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from alanine_dipeptide.data import load_energy_grid, load_topology_and_dihedrals, select_representative_conformers
from alanine_dipeptide.plotting import (
    RAMACHANDRAN_REGIONS,
    plot_denoiser_comparison,
    plot_equilibrium_three_setups,
    plot_ramachandran_and_energy_fit,
    ramachandran_histogram,
    visualize_alanine_dipeptide,
    VACUUM_STATE_CENTERS
)
from alanine_dipeptide.potential import (
    RT_300K,
    boltzmann_grid_distribution,
    energy_fit_diagnostics,
    equilibrium_diagnostics,
    fit_energy_surrogate,
    sample_langevin,
    sample_parallel_tempering,
    tabulated_grid_distribution,
    uniform_grid_initial_positions,
    wrap_angles,
)
from alanine_dipeptide.prepare import download_aldp
from alanine_dipeptide.rendering import render_conformers
from mueller_brown.metrics import probability_metrics
from diffusion.denoiser import Denoiser
from diffusion.train import edm_denoising_error, train_loop, weighted_denoising_error
from visualization.utils import setup_plotting
from milestones.paths import FINAL_FRAME_URL

VACUUM_STATE_CENTERS = {
    r"$C_{7\mathrm{eq}}$": np.array([-1.377, 1.094]),
    r"$C_5$": np.array([-2.577, 2.789]),
    r"$C_{7\mathrm{ax}}$": np.array([1.094, -0.882]),
}


def ensure_energy_grid(path):
    """Tabulated (phi, psi, U) grid of the paper; downloaded once from the pinned upstream commit."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FINAL_FRAME_URL, path)
        print(f"Downloaded {path}")
    return path


def _tabulated_boltzmann_samples(grid, n_samples, *, kT, seed=42):
    """Draw i.i.d. Boltzmann samples with periodic sub-cell jitter from the tabulated energy grid."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.softmax(-grid.energies.double() / kT, dim=0)
    indices = torch.multinomial(weights, n_samples, replacement=True, generator=generator)
    centers = grid.angles[indices]
    spacing = centers.new_tensor([2 * np.pi / n for n in grid.shape])
    jitter = torch.rand(centers.shape, generator=generator, dtype=centers.dtype) - 0.5
    return wrap_angles(centers + jitter * spacing)


def _vacuum_state_labels(centers):
    """Map discovered basin centers in radians to the nearest vacuum alanine state name."""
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


def run_alanine(
    energy_grid,
    output,
    *,
    seed=42,
    sample_steps=1000,
    epochs=200,
    num_samples=None,
    kT=RT_300K,
):
    """Fit the alanine energy surrogate, sample RELD equilibrium frames, and train Baseline + EDM denoisers."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    grid = load_energy_grid(energy_grid)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    energy, energy_history = fit_energy_surrogate(
        grid, epochs=8192, batch_size=None, lr=1e-3, validation_fraction=0.0, seed=seed
    )
    fit = energy_fit_diagnostics(energy, grid)
    torch.save(energy.state_dict(), output / "energy.pt")
    print(f"Energy surrogate fitted on {energy_history['n_train']:,} grid points.", flush=True)

    # 1. Equilibrium sampling: Langevin (120.3 K), Langevin (300 K), and RELD (300 K)
    initial_ld = uniform_grid_initial_positions(side=128)
    walk_120k = sample_langevin(
        energy, n_chains=len(initial_ld), initial=initial_ld, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=1.0, seed=seed + 1
    )
    walk_300k = sample_langevin(
        energy, n_chains=len(initial_ld), initial=initial_ld, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=kT, seed=seed + 1
    )
    reld_kwargs = dict(n_chains=1024, n_replicas=4, dt=0.0005, max_dt=0.005, kT=kT, max_temp_ratio=12.0, swap_every=2, seed=seed + 59)
    walk_reld_full = sample_parallel_tempering(energy, n_rounds=120, steps_per_round=125, burn_in=0, **reld_kwargs)
    walk_reld = sample_parallel_tempering(energy, n_rounds=80, steps_per_round=125, burn_in=5000, **reld_kwargs)

    eq_120k = equilibrium_diagnostics(energy, grid, walk_120k, kT=1.0)
    eq_300k = equilibrium_diagnostics(energy, grid, walk_300k, kT=kT)
    eq_reld = equilibrium_diagnostics(energy, grid, walk_reld, kT=kT)
    eq_reld_full = equilibrium_diagnostics(energy, grid, walk_reld_full, kT=kT)
    names_120k = _vacuum_state_labels(eq_120k["basin_centers"])
    names_300k = _vacuum_state_labels(eq_300k["basin_centers"])
    names_reld = _vacuum_state_labels(eq_reld["basin_centers"])

    train = walk_reld.samples.float()  # (81_920, 2)
    n_plot = len(train)
    tab_120 = _tabulated_boltzmann_samples(grid, n_plot, kT=1.0, seed=seed).numpy()
    tab_300 = _tabulated_boltzmann_samples(grid, n_plot, kT=kT, seed=seed).numpy()

    states_300k = list(zip(names_300k, [tuple(c) for c in eq_300k["basin_centers"].tolist()]))
    plot_ramachandran_and_energy_fit(tab_300, grid, fit, output / "alanine_energy_fit.pdf", states=states_300k)

    plot_equilibrium_three_setups(
        [
            {
                "heading": r"A  Langevin dynamics ($T = 120.3\,\mathrm{K}$), $81.92\mathrm{M}$ energy evaluations (Karczewski et al., 2026)",
                "tab_samples": tab_120,
                "sim_samples": walk_120k.samples.numpy(),
                "eq": eq_120k,
                "names": names_120k,
                "burn_in": 0,
                "include_initial": True,
                "xlabel": "Simulation steps per chain",
            },
            {
                "heading": r"B  Langevin dynamics ($T = 300\,\mathrm{K}$), $81.92\mathrm{M}$ energy evaluations (Ours)",
                "tab_samples": tab_300,
                "sim_samples": walk_300k.samples.numpy(),
                "eq": eq_300k,
                "names": names_300k,
                "burn_in": 0,
                "include_initial": True,
                "xlabel": "Simulation steps per chain",
            },
            {
                "heading": r"C  Replica-exchange Langevin dynamics ($T = 300\,\mathrm{K}$), $61.44\mathrm{M}$ energy evaluations (Ours)",
                "tab_samples": tab_300,
                "sim_samples": train.numpy(),
                "eq": eq_reld,
                "names": names_reld,
                "burn_in": walk_reld.burn_in,
                "show_burn_in": True,
                "burn_in_steps": np.r_[0, eq_reld_full["langevin_steps"][:40].numpy()],
                "burn_in_fractions": np.vstack([eq_reld_full["initial_fractions"].numpy()[None, :], eq_reld_full["round_fractions"][:40].numpy()]),
                "include_initial": False,
                "xlabel": "Simulation steps per chain",
            },
        ],
        output / "alanine_equilibrium.pdf",
        bins=60,
    )
    print(f"RELD complete. Training Baseline and EDM denoisers on {len(train):,} frames.", flush=True)

    # 2. Baseline VP and EDM-preconditioned VP denoisers
    torch.manual_seed(seed)
    baseline = Denoiser()
    baseline_optimizer = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    baseline_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(baseline_optimizer, T_max=epochs)
    baseline_history = train_loop(
        train, weighted_denoising_error, epochs=epochs, BS=1024, model=baseline, optimizer=baseline_optimizer, seed=seed + 2, scheduler=baseline_scheduler
    )
    n_generated = len(train) if num_samples is None else num_samples
    generated_baseline = baseline.sample(n_generated, sample_steps, seed=seed + 3, batch_size=20480).cpu()
    baseline_schedule = baseline.noise_schedule.histogram()

    torch.manual_seed(seed)
    edm = Denoiser(sigma_data=float(train.std().item()))
    edm_optimizer = torch.optim.AdamW(edm.parameters(), lr=1e-3)
    edm_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(edm_optimizer, T_max=epochs)
    edm_history = train_loop(
        train,
        edm_denoising_error,
        epochs=epochs,
        BS=1024,
        model=edm,
        optimizer=edm_optimizer,
        seed=seed + 2,
        adaptive_schedule=False,
        scheduler=edm_scheduler,
    )
    generated_edm = edm.sample(n_generated, sample_steps, seed=seed + 3, batch_size=20480).cpu()

    torch.save(baseline.state_dict(), output / "denoiser_baseline.pt")
    torch.save(edm.state_dict(), output / "denoiser_edm.pt")
    np.savez_compressed(
        output / "alanine_samples.npz",
        train=train.numpy(),
        generated_baseline=generated_baseline.numpy(),
        generated_edm=generated_edm.numpy(),
    )
    plot_denoiser_comparison(
        train.numpy(),
        generated_baseline.numpy(),
        generated_edm.numpy(),
        baseline_history,
        baseline_schedule,
        edm_history,
        output,
    )

    # 3. Distributional evaluation using Milestone 1's probability_metrics
    ref_grid = tabulated_grid_distribution(grid, kT=kT, bins=60)
    surr_grid = boltzmann_grid_distribution(energy, kT=kT, bins=60)
    hist_120k, _, _ = ramachandran_histogram(walk_120k.samples.numpy(), bins=60)
    hist_300k, _, _ = ramachandran_histogram(walk_300k.samples.numpy(), bins=60)
    hist_reld, _, _ = ramachandran_histogram(train.numpy(), bins=60)
    hist_base, _, _ = ramachandran_histogram(generated_baseline.numpy(), bins=60)
    hist_edm, _, _ = ramachandran_histogram(generated_edm.numpy(), bins=60)

    with (output / "alanine_metrics.txt").open("w") as file:
        print(f"Energy fit RMSE, MAE (full grid): {fit['rmse']:.6f}, {fit['mae']:.6f}", file=file)
        print(f"Largest energy error: {fit['max_abs_error']:.6f} at {fit['max_error_angles']}", file=file)
        print("Thermal energy kT (kJ/mol):", kT, file=file)
        print("Basin names:", names_reld, file=file)
        print("RELD energy evaluations:", walk_reld.energy_evaluations, file=file)
        print("RELD temperatures (kJ/mol):", walk_reld.temperatures.tolist(), file=file)
        print("RELD swap acceptance rates:", walk_reld.swap_acceptance_rates.tolist(), file=file)
        print("Surrogate vs Reference (60x60):", probability_metrics(ref_grid, surr_grid), file=file)
        print("Langevin 120.3K vs Reference (60x60):", probability_metrics(ref_grid, hist_120k), file=file)
        print("Langevin 300K vs Reference (60x60):", probability_metrics(ref_grid, hist_300k), file=file)
        print("RELD 300K vs Reference (60x60):", probability_metrics(ref_grid, hist_reld), file=file)
        print("RELD 300K vs Surrogate (60x60):", probability_metrics(surr_grid, hist_reld), file=file)
        print("Baseline loss (initial, final):", baseline_history["train"][0], baseline_history["train"][-1], file=file)
        print("EDM loss (initial, final):", edm_history["train"][0], edm_history["train"][-1], file=file)
        print("Baseline vs Reference (60x60):", probability_metrics(ref_grid, hist_base), file=file)
        print("Baseline vs RELD (60x60):", probability_metrics(hist_reld, hist_base), file=file)
        print("EDM vs Reference (60x60):", probability_metrics(ref_grid, hist_edm), file=file)
        print("EDM vs RELD (60x60):", probability_metrics(hist_reld, hist_edm), file=file)
        print(
            "Positive psi edge mass (RELD, Baseline, EDM):",
            (train[:, 1] > torch.pi - 0.25).float().mean().item(),
            (generated_baseline[:, 1] > torch.pi - 0.25).float().mean().item(),
            (generated_edm[:, 1] > torch.pi - 0.25).float().mean().item(),
            file=file,
        )


def generate_figure(data_root, output):
    """Write the PDF and PNG."""
    torch.set_num_threads(1)
    setup_plotting()
    trajectory_file = download_aldp(data_root)
    topology, angles = load_topology_and_dihedrals(trajectory_file)
    structures, representatives = select_representative_conformers(trajectory_file, angles, RAMACHANDRAN_REGIONS)
    conformer_images = render_conformers(structures, topology)
    fig = visualize_alanine_dipeptide(angles, conformer_images, representatives)
    fig.canvas.draw()
    fig.canvas.draw()
    fig.set_layout_engine("none")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(output.with_suffix("." + suffix), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"Saved {output}.pdf and {output}.png")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_alanine(root / "data" / "aldp" / "final_frame.dat", root / "data" / "ms2_alanine")
