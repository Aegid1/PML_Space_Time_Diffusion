"""Milestone 1, Müller–Brown: MD data, score model, metrics (Tables 1-2) and the report figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import torch
from torch.optim import AdamW

from diffusion.data import HDF5Dataset
from diffusion.energy_model import EnergyScoreModel, load_energy_model
from diffusion.schedules import VP
from diffusion.train import train_score_loop
from milestones.paths import missing, mueller_brown_data
from mueller_brown.analysis import assign_states, boltzmann_state_fractions, make_grid, minimum_energy_path, running_state_fractions
from mueller_brown.generate_data import generate_data
from mueller_brown.metrics import boltzmann_quadrature, density_modes, evaluate, learned_energy, reference_density
from mueller_brown.plotting import configure_energy_scale, relative_potential_contours, visualize_density_comparison, visualize_energy_landscapes, visualize_md_sampling_diagnostics, visualize_mueller_brown_equilibrium, visualize_mueller_brown_minimum_energy_path
from mueller_brown.potential import X_RANGE, Y_RANGE
from simulation.langevin import load_trajectory
from visualization.utils import DOUBLE_COLUMN_WIDTH, FIGURE_HEIGHT, setup_plotting

MD_SETTINGS = dict(md_steps=5_000_000, epochs=180, sampling_steps=1000, n_generated=None)


def ensure_data_and_model(force=False):
    """MD trajectory, trained score model and generated samples; existing files are reused unless force."""
    data_dir = mueller_brown_data()
    trajectory, model_path, generated_path = data_dir / "traj0.h5", data_dir / "model.pt", data_dir / "figure_generated_samples.npy"
    torch.set_num_threads(1)
    if force or missing(trajectory):
        generate_data(data_dir, train_steps=MD_SETTINGS["md_steps"])
    if force or missing(model_path):
        torch.manual_seed(42)
        data = HDF5Dataset(trajectory)
        model = EnergyScoreModel(dim=2, hidden_dim=92, n_layers=3)
        try:
            train_score_loop(data, MD_SETTINGS["epochs"], 128, model, AdamW(model.parameters(), lr=3e-4))
        finally:
            data.close()
        torch.save(model.state_dict(), model_path)
        print(f"Saved {model_path}")
    if force or missing(generated_path):
        samples = load_trajectory(trajectory)[0]
        n_generated = MD_SETTINGS["n_generated"] or len(samples)
        generated = load_energy_model(model_path).sample(n_generated, num_steps=MD_SETTINGS["sampling_steps"], seed=42)
        np.save(generated_path, generated.numpy())
        print(f"Saved {generated_path}")
    return data_dir


def run_metrics(data_dir, output):
    """Force check, sampling metrics (Table 1) and energy PMF errors (Table 2) -> metrics.json."""
    model = load_energy_model(data_dir / "model.pt")
    samples = load_trajectory(data_dir / "traj0.h5")[0]
    generated = torch.from_numpy(np.load(data_dir / "figure_generated_samples.npy"))
    results = evaluate(samples, generated, model)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {output / 'metrics.json'}")
    return results


TIMES = (0.0, 0.02, 0.04, 0.06, 0.10, 0.15, 0.25, 0.40, 0.65, 1.0)
# Shared plot boxes for paired panels.
PAIR_BOXES = ((0.08070655856918241, 0.13472222222222222, 0.3608280922431866, 0.7493686868686867),
              (0.5212880473335952, 0.13472222222222222, 0.36082809224318657, 0.7493686868686867))
PAIR_COLORBAR = (0.9041928721174004, 0.13472222222222222, 0.03532277206498957, 0.7493686868686867)
PAIR_HEADINGS = ((0.01, 0.9818181818181818), (0.4802907443822064, 0.9818181818181818))


def save_figure(fig, path, height=FIGURE_HEIGHT, paired=False):
    fig.set_size_inches(DOUBLE_COLUMN_WIDTH, height)
    padding = 0.035 if getattr(fig, "_compact_energy_layout", False) else 0.08
    fig.get_layout_engine().set(w_pad=padding, h_pad=0.04)
    if getattr(fig, "_compact_energy_layout", False):
        fig.get_layout_engine().set(wspace=0.02)
    fig.canvas.draw()
    fig.canvas.draw()
    fig.set_layout_engine("none")
    if paired:
        for axis, box in zip(fig.axes[:2], PAIR_BOXES):
            axis.set_xlim(X_RANGE)
            axis.set_ylim(Y_RANGE)
            axis.set_position(box)
        fig.axes[-1].set_position(PAIR_COLORBAR)
        fig.axes[-1].yaxis.labelpad = 2
        for heading, position in zip(fig._panel_heading_artists, PAIR_HEADINGS):
            heading.set_position(position)
    bounds = Bbox.from_bounds(*fig._export_bbox_inches) if hasattr(fig, "_export_bbox_inches") else None
    for suffix in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + suffix), dpi=300, bbox_inches=bounds, pad_inches=0)
    plt.close(fig)
    print(f"Saved {path.name}")


def make_figures(samples, generated, model, config, start, output):
    """Use the report's 60x60 grids, contour levels and panel layouts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    setup_plotting()
    X, Y = make_grid(X_RANGE, Y_RANGE, n=60)
    configure_energy_scale(samples, config.kT)
    contours = relative_potential_contours(X, Y, config.kT)
    path, stationary = minimum_energy_path()
    save_figure(visualize_mueller_brown_minimum_energy_path(X, Y, path, stationary), output / "mueller_brown_potential", paired=True)
    save_figure(visualize_mueller_brown_equilibrium(samples, start, X, Y, config.kT), output / "mueller_brown_equilibrium", paired=True)

    states = assign_states(samples)
    fractions = running_state_fractions(states, 3)
    expected = boltzmann_state_fractions(config.kT)
    fig = visualize_md_sampling_diagnostics(samples, states, fractions, config.dt, expected, first_step=config.save_every, save_every=config.save_every)
    save_figure(fig, output / "running_state_fractions", height=2 * FIGURE_HEIGHT)
    save_figure(visualize_density_comparison(samples, generated, X, Y), output / "density_comparison", paired=True)

    vp = VP()
    source = boltzmann_quadrature()
    x, y = np.linspace(*X_RANGE, 60), np.linspace(*Y_RANGE, 60)
    reference = [reference_density(x, y, *source[:4], time, vp)[1] for time in TIMES]
    learned = [learned_energy(model, x, y, time) for time in TIMES]
    modes = []
    for time, energy in zip(TIMES, reference):
        minima = density_modes(np.exp(-(energy - energy.min())), x, y)
        # The shallow C minimum at t=0.04 is unresolved on the display grid.
        if time == 0.04:
            minima.append({"x": 0.03377165124496736, "y": 0.40065434708715697})
        modes.append(minima)
    learned_modes = [density_modes(np.exp(-(energy - energy.min())), x, y) for energy in learned]
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 2 * FIGURE_HEIGHT), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1), hspace=0)
    for panel, title, energies, minima in ((top, "A  Reference energy landscapes", reference, modes),
                                         (bottom, "B  Learned energy landscapes", learned, learned_modes)):
        panel.suptitle(title, x=0.01, ha="left", fontsize=8, fontweight="bold")
        visualize_energy_landscapes(x, y, energies, vp, torch.tensor(TIMES, dtype=torch.float64), modes=minima, n_cols=5, height=FIGURE_HEIGHT, compact=True, clean_potential_grid=(X, Y) if panel is top else None, figure=panel, contour_levels=contours["relative_levels"], contour_linestyles=contours["linestyles"])
    fig._compact_energy_layout = True
    save_figure(fig, output / "reference_learned_energy_landscapes", height=2 * FIGURE_HEIGHT)


def run_figures(data_dir, output):
    model = load_energy_model(data_dir / "model.pt")
    samples, config, start, _, _ = load_trajectory(data_dir / "traj0.h5")
    generated = torch.from_numpy(np.load(data_dir / "figure_generated_samples.npy"))
    make_figures(samples, generated, model, config, start, output)
