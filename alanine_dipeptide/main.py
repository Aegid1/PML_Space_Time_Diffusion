from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from alanine_dipeptide.data import load_energy_grid, load_topology_and_dihedrals, select_representative_conformers
from alanine_dipeptide.prepare import download_aldp
from alanine_dipeptide.plotting import (
    RAMACHANDRAN_REGIONS,
    plot_denoiser,
    plot_energy_fit,
    plot_equilibrium,
    ramachandran_histogram,
    visualize_alanine_dipeptide,
)
from alanine_dipeptide.potential import (
    energy_fit_diagnostics,
    equilibrium_diagnostics,
    fit_energy_surrogate,
    sample_langevin,
    uniform_grid_initial_positions,
)
from alanine_dipeptide.rendering import render_conformers
from model.model import Denoiser
from model.train import train_loop, weighted_denoising_error
from model.vp import alpha_sigma
from visualization.utils import setup_plotting


def run_alanine(
    energy_grid,
    output,
    *,
    seed=42,
    sample_steps=250,
    num_samples=None,
):
    """Fit the alanine energy surrogate, sample Langevin trajectories, and train the VP denoiser."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    grid = load_energy_grid(energy_grid)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    energy, energy_history = fit_energy_surrogate(
        grid, epochs=8192, batch_size=None, lr=1e-3, validation_fraction=0.0, seed=seed
    )
    fit = energy_fit_diagnostics(energy, grid)
    torch.save(energy.state_dict(), output / "energy.pt")
    plot_energy_fit(grid, fit, output / "alanine_energy_fit.pdf")
    print(f"Energy surrogate fitted on {energy_history['n_train']:,} grid points.", flush=True)

    dynamics = dict(n_rounds=5, steps_per_round=1000, dt=0.0005)
    discard_rounds = 0
    train_initial = uniform_grid_initial_positions(side=128)
    train_walk = sample_langevin(energy, n_chains=len(train_initial), initial=train_initial, seed=seed + 1, **dynamics)
    equilibrium = equilibrium_diagnostics(energy, grid, train_walk)
    plot_equilibrium(equilibrium, discard_rounds, output / "alanine_equilibrium.pdf")
    train = train_walk.rounds[discard_rounds:].reshape(-1, 2)  # (N_train, 2)
    print(f"Langevin complete. Training denoiser on {len(train):,} frames.", flush=True)

    denoiser = Denoiser()
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=1e-3)
    denoiser_history = train_loop(
        train,
        weighted_denoising_error,
        epochs=50,
        BS=1024,
        model=denoiser,
        optimizer=optimizer,
        validation_data=None,
        seed=seed + 2,
    )
    n_generated = len(train) if num_samples is None else num_samples
    generated = denoiser.sample(n_generated, sample_steps, seed=seed + 3).cpu()
    schedule = denoiser.noise_schedule.histogram()
    torch.save(denoiser.state_dict(), output / "denoiser.pt")
    np.savez_compressed(output / "alanine_samples.npz", train=train.numpy(), generated=generated.numpy())
    plot_denoiser(train, generated, denoiser_history, schedule, output)

    train_hist, _, _ = ramachandran_histogram(train, bins=60)
    generated_hist, _, _ = ramachandran_histogram(generated, bins=60)
    near_boundary = train.abs() >= torch.pi - 0.25
    rng = torch.Generator().manual_seed(seed + 4)
    noise = torch.randn(train.shape, dtype=train.dtype, generator=rng)
    lam = train.new_full((len(train),), 4.0)
    with torch.no_grad():
        alpha, sigma = alpha_sigma(lam)
        noisy = alpha[:, None] * train + sigma[:, None] * noise
        error = (denoiser(noisy, lam) - train).abs()

    with (output / "alanine_metrics.txt").open("w") as file:
        print(f"Energy fit RMSE, MAE (full grid): {fit['rmse']:.6f}, {fit['mae']:.6f}", file=file)
        print(f"Largest energy error: {fit['max_abs_error']:.6f} at {fit['max_error_angles']}", file=file)
        print("Energy evaluations (fit):", energy_history["training_energy_evaluations"], file=file)
        print("Force evaluations (training):", train_walk.energy_evaluations, file=file)
        print("Training frames:", len(train), file=file)
        print("Generated samples:", len(generated), file=file)
        print("Boltzmann basin populations:", equilibrium["boltzmann_weights"].tolist(), file=file)
        print("Training basin populations:", equilibrium["cumulative_fractions"][-1].tolist(), file=file)
        print("Training TV by round:", equilibrium["cumulative_total_variation"].tolist(), file=file)
        print("Energy surrogate parameters:", sum(parameter.numel() for parameter in energy.parameters()), file=file)
        print("Denoiser parameters:", sum(parameter.numel() for parameter in denoiser.parameters()), file=file)
        print("Training weighted loss (initial, final):", denoiser_history["train"][0], denoiser_history["train"][-1], file=file)
        peak = int(np.argmax(schedule["density"]))
        print("Peak log-SNR bin:", schedule["bin_edges"][peak:peak + 2], file=file)
        print("Sampling steps:", sample_steps, file=file)
        print(f"Histogram TV (generated, training, 60x60): {0.5 * np.abs(generated_hist - train_hist).sum():.6f}", file=file)
        print("Training boundary counts (phi, psi):", near_boundary.sum(0).tolist(), file=file)
        print("Positive psi edge mass (generated, training):", (generated[:, 1] > torch.pi - 0.25).float().mean().item(), (train[:, 1] > torch.pi - 0.25).float().mean().item(), file=file)
        print("Psi MAE at log-SNR 4 (boundary, interior):", error[near_boundary[:, 1], 1].mean().item(), error[~near_boundary[:, 1], 1].mean().item(), file=file)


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
