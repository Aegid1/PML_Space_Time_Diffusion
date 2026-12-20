"""Milestone 2 pipeline: Gaussian check, ala2 surrogate/RELD/denoisers, geodesics & report figures."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

if __name__ == "__main__" and __package__ is None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo_root), str(repo_root / "src")]

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from ala2.data import ensure_energy_grid, load_energy_grid
from ala2.plotting import (
    VACUUM_STATE_CENTERS,
    plot_denoiser_comparison,
    plot_equilibrium_three_setups,
    plot_ramachandran_and_energy_fit,
    ramachandran_histogram,
    vacuum_state_labels,
)
from ala2.potential import (
    basin_percentages,
    boltzmann_grid_distribution,
    energy_fit_diagnostics,
    equilibrium_diagnostics,
    fit_energy_surrogate,
    nearest_cell_indices,
    surrogate_boltzmann_samples,
    tabulated_boltzmann_samples,
    tabulated_grid_distribution,
)
from diffusion.denoiser import Denoiser
from diffusion.train import edm_denoising_error, train_loop, weighted_denoising_error
from geometry import geodesics
from geometry.reference import run_geometry
from pipelines.milestone1 import ensure_mueller_brown
from pipelines.paths import ala2_data, missing, results
from plotting.geodesics import make_report_figures
from simulation.metrics import probability_metrics
from simulation.overdamped import (
    RT_300K,
    sample_langevin,
    sample_parallel_tempering,
    uniform_grid_initial_positions,
)


def train_and_sample(
    train,
    loss_fn,
    *,
    epochs,
    batch_size,
    lr,
    sample_steps,
    num_samples,
    seed,
    sigma_data=None,
    adaptive_schedule=True,
):
    """Train a VP denoiser with AdamW + cosine decay and draw ancestral samples."""
    torch.manual_seed(seed)
    model = Denoiser(sigma_data=sigma_data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = train_loop(
        train,
        loss_fn,
        epochs=epochs,
        batch_size=batch_size,
        model=model,
        optimizer=optimizer,
        seed=seed + 2,
        adaptive_schedule=adaptive_schedule,
        scheduler=scheduler,
    )
    samples = model.sample(num_samples, sample_steps, seed=seed + 3, batch_size=20480).cpu()
    return model, history, samples


@torch.no_grad()
def boundary_diagnostics(reference_hist, generated_hist, model, loss_fn, train_samples, *, seed=42, draws=20):
    """Compare training loss and conditional JSD on the outermost grid cells vs. the interior."""
    bins = reference_hist.shape[0]
    border = np.zeros((bins, bins), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    border_jsd = probability_metrics(
        reference_hist[border] / reference_hist[border].sum(),
        generated_hist[border] / generated_hist[border].sum(),
    )["js_divergence_nats"]
    interior_jsd = probability_metrics(
        reference_hist[~border] / reference_hist[~border].sum(),
        generated_hist[~border] / generated_hist[~border].sum(),
    )["js_divergence_nats"]

    i_idx, j_idx = nearest_cell_indices(train_samples.numpy(), (bins, bins))
    pt_border = (i_idx == 0) | (i_idx == bins - 1) | (j_idx == 0) | (j_idx == bins - 1)
    param = next(model.parameters())
    x0 = train_samples.to(device=param.device, dtype=param.dtype)
    rng = torch.Generator(device=param.device).manual_seed(seed)
    losses = torch.zeros(len(x0), device=param.device, dtype=param.dtype)
    model.eval()
    for _ in range(draws):
        lam = torch.empty(len(x0), device=param.device, dtype=param.dtype).uniform_(-12.0, 12.0, generator=rng)
        eps = torch.randn(x0.shape, device=param.device, dtype=param.dtype, generator=rng)
        losses += loss_fn(model, x0, lam, eps) / draws
    losses_cpu = losses.cpu()
    return {
        "border_loss": float(losses_cpu[pt_border].mean()),
        "interior_loss": float(losses_cpu[~pt_border].mean()),
        "border_jsd": float(border_jsd),
        "interior_jsd": float(interior_jsd),
    }


def run_ala2(
    energy_grid,
    output,
    *,
    seed=42,
    sample_steps=1000,
    epochs=200,
    kT=RT_300K,
):
    """Fit the ala2 energy surrogate, sample RELD equilibrium frames, and train Baseline + EDM denoisers."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    grid = load_energy_grid(energy_grid)
    bins = grid.shape[0]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    energy, energy_history = fit_energy_surrogate(grid, epochs=8192, lr=1e-3, seed=seed)
    fit = energy_fit_diagnostics(energy, grid)
    torch.save(energy.state_dict(), output / "energy.pt")
    print(
        f"Energy surrogate fitted on {energy_history['n_train']:,} grid points "
        f"(RMSE={fit['rmse']:.3f}, MAE={fit['mae']:.3f}, "
        f"border RMSE={fit['border_rmse']:.3f}, interior RMSE={fit['interior_rmse']:.3f}, "
        f"max={fit['max_abs_error']:.3f} kJ/mol at {tuple(round(a, 3) for a in fit['max_error_angles'])}).",
        flush=True,
    )

    # 1. Equilibrium sampling: Langevin (120.3 K), Langevin (300 K), and RELD (300 K)
    initial_ld = uniform_grid_initial_positions(side=128)
    walk_120k = sample_langevin(
        energy, n_chains=len(initial_ld), initial=initial_ld, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=1.0, seed=seed + 1
    )
    walk_300k = sample_langevin(
        energy, n_chains=len(initial_ld), initial=initial_ld, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=kT, seed=seed + 1
    )
    burn_in_steps = 5000
    steps_per_round = 125
    burn_in_rounds = burn_in_steps // steps_per_round
    walk_reld_full = sample_parallel_tempering(
        energy,
        n_chains=1024,
        n_replicas=4,
        n_rounds=120,
        steps_per_round=steps_per_round,
        burn_in=0,
        dt=0.0005,
        max_dt=0.005,
        kT=kT,
        max_temp_ratio=12.0,
        swap_every=2,
        seed=seed + 59,
    )
    walk_reld = replace(walk_reld_full, rounds=walk_reld_full.rounds[burn_in_rounds:], burn_in=burn_in_steps)

    eq_120k = equilibrium_diagnostics(energy, grid, walk_120k, kT=1.0)
    eq_300k = equilibrium_diagnostics(energy, grid, walk_300k, kT=kT)
    eq_reld = equilibrium_diagnostics(energy, grid, walk_reld, kT=kT)
    eq_reld_full = equilibrium_diagnostics(energy, grid, walk_reld_full, kT=kT)
    names_120k = vacuum_state_labels(eq_120k["basin_centers"])
    names_300k = vacuum_state_labels(eq_300k["basin_centers"])
    names_reld = vacuum_state_labels(eq_reld["basin_centers"])

    train = walk_reld.samples.float()  # (81_920, 2)
    tab_300 = tabulated_boltzmann_samples(grid, len(train), kT=kT, seed=seed).numpy()
    surr_120 = surrogate_boltzmann_samples(energy, grid, len(train), kT=1.0, seed=seed).numpy()
    surr_300 = surrogate_boltzmann_samples(energy, grid, len(train), kT=kT, seed=seed).numpy()

    states_300k = [(lbl, tuple(VACUUM_STATE_CENTERS[lbl].tolist())) for lbl in (r"$C_5$", r"$C_{7\mathrm{eq}}$", r"$C_{7\mathrm{ax}}$")]
    plot_ramachandran_and_energy_fit(
        tab_300,
        grid,
        fit,
        output / "ala2_energy_fit.pdf",
        states=states_300k,
        basin_labels=eq_300k["basin_labels"].numpy(),
        bins=bins,
    )

    plot_equilibrium_three_setups(
        [
            {
                "heading": r"A  Langevin dynamics ($T = 120.3\,\mathrm{K}$), $81.92\mathrm{M}$ energy evaluations (Karczewski et al., 2026)",
                "tab_samples": surr_120,
                "sim_samples": walk_120k.samples.numpy(),
                "eq": eq_120k,
                "names": names_120k,
            },
            {
                "heading": r"B  Langevin dynamics ($T = 300\,\mathrm{K}$), $81.92\mathrm{M}$ energy evaluations (Ours)",
                "tab_samples": surr_300,
                "sim_samples": walk_300k.samples.numpy(),
                "eq": eq_300k,
                "names": names_300k,
            },
            {
                "heading": r"C  Replica-exchange Langevin dynamics ($T = 300\,\mathrm{K}$), $61.44\mathrm{M}$ energy evaluations (Ours)",
                "tab_samples": surr_300,
                "sim_samples": train.numpy(),
                "eq": eq_reld,
                "names": names_reld,
                "burn_in": walk_reld.burn_in,
                "burn_in_steps": np.r_[0, eq_reld_full["langevin_steps"][:burn_in_rounds].numpy()],
                "burn_in_fractions": np.vstack([
                    eq_reld_full["initial_fractions"].numpy()[None, :],
                    eq_reld_full["round_fractions"][:burn_in_rounds].numpy(),
                ]),
            },
        ],
        output / "ala2_equilibrium.pdf",
        bins=bins,
    )
    print(f"RELD complete. Training Baseline and EDM denoisers on {len(train):,} frames.", flush=True)

    # 2. Baseline VP and EDM-preconditioned VP denoisers
    n_generated = len(train)
    baseline, baseline_history, generated_baseline = train_and_sample(
        train,
        weighted_denoising_error,
        epochs=epochs,
        batch_size=1024,
        lr=1e-3,
        sample_steps=sample_steps,
        num_samples=n_generated,
        seed=seed,
    )
    baseline_schedule = baseline.noise_schedule.histogram()

    edm, edm_history, generated_edm = train_and_sample(
        train,
        edm_denoising_error,
        epochs=epochs,
        batch_size=1024,
        lr=1e-3,
        sample_steps=sample_steps,
        num_samples=n_generated,
        seed=seed,
        sigma_data=float(train.std().item()),
        adaptive_schedule=False,
    )

    torch.save(baseline.state_dict(), output / "denoiser_baseline.pt")
    torch.save(edm.state_dict(), output / "denoiser_edm.pt")
    np.savez_compressed(
        output / "ala2_samples.npz",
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
        bins=bins,
    )

    # 3. Distributional evaluation
    ref_grid = tabulated_grid_distribution(grid, kT=kT)
    surr_grid = boltzmann_grid_distribution(energy, kT=kT, bins=bins)
    surr_grid_120 = boltzmann_grid_distribution(energy, kT=1.0, bins=bins)
    hist_120k, _, _ = ramachandran_histogram(walk_120k.samples.numpy(), bins=bins)
    hist_300k, _, _ = ramachandran_histogram(walk_300k.samples.numpy(), bins=bins)
    hist_reld, _, _ = ramachandran_histogram(train.numpy(), bins=bins)
    hist_base, _, _ = ramachandran_histogram(generated_baseline.numpy(), bins=bins)
    hist_edm, _, _ = ramachandran_histogram(generated_edm.numpy(), bins=bins)

    labels_300k = eq_300k["basin_labels"].numpy()
    n_basins = len(names_reld)
    sched_edges = np.asarray(baseline_schedule["bin_edges"])
    sched_dens = np.asarray(baseline_schedule["density"])
    sched_probs = np.asarray(baseline_schedule["probabilities"])
    peak_idx = int(np.argmax(sched_dens))
    high_snr_mask = sched_edges[:-1] >= 6.0 - 1e-6

    base_boundary = boundary_diagnostics(hist_reld, hist_base, baseline, weighted_denoising_error, train, seed=seed)
    edm_boundary = boundary_diagnostics(hist_reld, hist_edm, edm, edm_denoising_error, train, seed=seed)
    for label, diag in (("Baseline", base_boundary), ("EDM", edm_boundary)):
        print(
            f"{label} outermost vs. interior: loss={diag['border_loss']:.3f} vs. {diag['interior_loss']:.3f}, "
            f"JSD={diag['border_jsd']:.3f} vs. {diag['interior_jsd']:.3f}.",
            flush=True,
        )

    with (output / "ala2_metrics.txt").open("w") as file:
        print(f"Energy fit RMSE, MAE (full grid): {fit['rmse']:.6f}, {fit['mae']:.6f}", file=file)
        print(f"Energy fit RMSE (border, interior): {fit['border_rmse']:.6f}, {fit['interior_rmse']:.6f}", file=file)
        print(f"Largest energy error: {fit['max_abs_error']:.6f} at {fit['max_error_angles']}", file=file)
        print("Thermal energy kT (kJ/mol):", kT, file=file)
        print("Basin names (300K):", names_reld, file=file)
        print("Basin names (120.3K):", names_120k, file=file)
        print("RELD energy evaluations:", walk_reld.energy_evaluations, file=file)
        print("RELD temperatures (kJ/mol):", walk_reld.temperatures.tolist(), file=file)
        print("RELD swap acceptance rates:", walk_reld.swap_acceptance_rates.tolist(), file=file)
        print(
            "Reference 300K exact p_ij basins (%):",
            [round(100.0 * float(ref_grid[labels_300k == k].sum()), 2) for k in range(n_basins)],
            file=file,
        )
        print("Reference 300K surrogate basins (%):", [round(100.0 * float(w), 2) for w in eq_300k["boltzmann_weights"]], file=file)
        print("Reference 120.3K surrogate basins (%):", [round(100.0 * float(w), 2) for w in eq_120k["boltzmann_weights"]], file=file)
        print("Langevin 120.3K basins (%):", [round(100.0 * float(x), 2) for x in eq_120k["cumulative_fractions"][-1]], file=file)
        print("Langevin 300K basins (%):", basin_percentages(walk_300k.samples.numpy(), labels_300k, n_basins), file=file)
        print("RELD 300K basins (%):", basin_percentages(train.numpy(), labels_300k, n_basins), file=file)
        print("Baseline basins (%):", basin_percentages(generated_baseline.numpy(), labels_300k, n_basins), file=file)
        print("EDM basins (%):", basin_percentages(generated_edm.numpy(), labels_300k, n_basins), file=file)
        print(f"Surrogate vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, surr_grid), file=file)
        print(f"Langevin 120.3K vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, hist_120k), file=file)
        print(f"Langevin 120.3K vs Surrogate ({bins}x{bins}):", probability_metrics(surr_grid_120, hist_120k), file=file)
        print(f"Langevin 300K vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, hist_300k), file=file)
        print(f"Langevin 300K vs Surrogate ({bins}x{bins}):", probability_metrics(surr_grid, hist_300k), file=file)
        print(f"RELD 300K vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, hist_reld), file=file)
        print(f"RELD 300K vs Surrogate ({bins}x{bins}):", probability_metrics(surr_grid, hist_reld), file=file)
        print("sigma_data (train.std()):", float(train.std().item()), file=file)
        print(
            f"q(lam) peak bin: [{sched_edges[peak_idx]:.2f}, {sched_edges[peak_idx + 1]:.2f}], "
            f"mass on [6, 12]: {float(sched_probs[high_snr_mask].sum()):.6f}",
            file=file,
        )
        print("Baseline loss (initial, final):", baseline_history["train"][0], baseline_history["train"][-1], file=file)
        print("EDM loss (initial, final):", edm_history["train"][0], edm_history["train"][-1], file=file)
        print(f"Baseline vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, hist_base), file=file)
        print(f"Baseline vs RELD ({bins}x{bins}):", probability_metrics(hist_reld, hist_base), file=file)
        print(f"EDM vs Reference ({bins}x{bins}):", probability_metrics(ref_grid, hist_edm), file=file)
        print(f"EDM vs RELD ({bins}x{bins}):", probability_metrics(hist_reld, hist_edm), file=file)
        print("Baseline outermost vs. interior:", base_boundary, file=file)
        print("EDM outermost vs. interior:", edm_boundary, file=file)
        print(
            "Positive psi edge mass (RELD, Baseline, EDM):",
            (train[:, 1] > torch.pi - 0.25).float().mean().item(),
            (generated_baseline[:, 1] > torch.pi - 0.25).float().mean().item(),
            (generated_edm[:, 1] > torch.pi - 0.25).float().mean().item(),
            file=file,
        )


def run(force=False, stage="all"):
    """Reproduce Milestone 2 results in results/milestone2. Existing artifacts are reused unless force."""
    output = results("milestone2")
    mb_dir = ensure_mueller_brown()
    ala2_dir = output / "ala2"
    energy_grid = ensure_energy_grid(ala2_data() / "final_frame.dat")

    if stage in ("all", "geometry"):
        run_geometry(output / "geometry")

    if stage in ("all", "ala2"):
        if force or missing(ala2_dir / "energy.pt", ala2_dir / "denoiser_edm.pt", ala2_dir / "ala2_samples.npz"):
            run_ala2(energy_grid, ala2_dir)

    if stage in ("all", "geodesics", "figures"):
        if stage in ("all", "geodesics") and (force or missing(output / "geodesics.pt")):
            geodesic_results = geodesics.compute(mb_dir, ala2_dir, output, geodesics.SETTINGS, grid_path=energy_grid)
        else:
            geodesic_results = geodesics.load(output)

    if stage in ("all", "figures"):
        geodesics.write_ablation_table(geodesic_results, output)
        make_report_figures(geodesic_results, ala2_dir, output / "figures", grid_path=energy_grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Milestone 2 pipeline.")
    parser.add_argument("--force", action="store_true", help="recompute finished steps")
    parser.add_argument(
        "--stage",
        choices=("all", "geometry", "ala2", "geodesics", "figures"),
        default="all",
        help="run only one stage",
    )
    args = parser.parse_args()
    run(force=args.force, stage=args.stage)
