"""Periodic energy surrogate fitting, downhill basins, and equilibrium diagnostics for alanine dipeptide (ala2)."""
import math

import numpy as np
import torch
from torch import nn

from simulation.overdamped import RT_300K, get_model_device_dtype, validate_kT, wrap_angles


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py)
class PotentialModel(nn.Module):
    """Fully connected SiLU network approximating a 2D potential surface."""

    def __init__(self, hidden_sizes):
        super().__init__()
        dims = (2, *hidden_sizes)
        blocks = [nn.Sequential(nn.Linear(in_d, out_d), nn.SiLU()) for in_d, out_d in zip(dims, dims[1:])]
        self.layers = nn.ModuleList([*blocks, nn.Linear(hidden_sizes[-1], 1)])

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        return out


class EnergyMLP(nn.Module):
    """Smooth potential surrogate mapping (phi, psi) angle pairs to scalar energies."""

    def __init__(self, hidden_sizes=(64, 64)):
        super().__init__()
        self.hidden_sizes = tuple(hidden_sizes)
        self.network = PotentialModel(self.hidden_sizes)

    def forward(self, x):
        return self.network(x).squeeze(-1)  # (*batch,)


def fit_energy_surrogate(grid, *, epochs=8192, lr=1e-3, seed=42):
    """Fit EnergyMLP to all tabulated grid nodes using full-batch Adam and energy MSE."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = EnergyMLP()
    device, dtype = get_model_device_dtype(model, grid.angles)
    angles = grid.angles.to(device=device, dtype=dtype)
    targets = grid.energies.to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    # Upstream energy_function_approximation.ipynb#L154-L173: full-batch Adam and energy MSE.
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(angles) - targets).square().mean()
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    model.eval()
    return model, {"train": train_losses, "n_train": len(angles)}


@torch.no_grad()
def energy_fit_diagnostics(model, grid):
    """Return full-grid predictions, residuals, and border vs. interior RMSE."""
    device, dtype = get_model_device_dtype(model, grid.angles)
    prediction = model(grid.angles.to(device=device, dtype=dtype)).cpu()
    residual = prediction - grid.energies
    abs_error = residual.abs()
    max_index = int(abs_error.argmax())
    border = torch.zeros(grid.shape, dtype=torch.bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    residual_grid = residual.reshape(grid.shape)
    return {
        "prediction": prediction,
        "residual": residual,
        "rmse": residual.square().mean().sqrt().item(),
        "mae": abs_error.mean().item(),
        "border_rmse": residual_grid[border].square().mean().sqrt().item(),
        "interior_rmse": residual_grid[~border].square().mean().sqrt().item(),
        "max_abs_error": abs_error[max_index].item(),
        "max_error_angles": grid.angles[max_index].tolist(),
    }


def evaluate_grid_energies(model, grid):
    """Evaluate a potential surrogate across all tabulated grid nodes in float64 on CPU."""
    device, dtype = get_model_device_dtype(model, grid.angles)
    return model(grid.angles.to(device=device, dtype=dtype)).cpu().double()


def nearest_cell_indices(samples, shape, origin=(-math.pi, -math.pi)):
    """Map periodic (phi, psi) samples to nearest grid-cell indices ``(i_phi, i_psi)``."""
    n_phi, n_psi = shape
    step_phi, step_psi = 2 * math.pi / n_phi, 2 * math.pi / n_psi
    if isinstance(samples, torch.Tensor):
        origin_t = samples.new_tensor(origin)
        steps_t = samples.new_tensor((step_phi, step_psi))
        cell = torch.floor((samples - origin_t) / steps_t + 0.5).long()
        return cell[..., 0] % n_phi, cell[..., 1] % n_psi
    arr = np.asarray(samples, dtype=np.float64)
    i_phi = np.floor((arr[..., 0] - origin[0]) / step_phi + 0.5).astype(np.int64) % n_phi
    i_psi = np.floor((arr[..., 1] - origin[1]) / step_psi + 0.5).astype(np.int64) % n_psi
    return i_phi, i_psi


def tabulated_boltzmann_samples(grid, n_samples, *, kT, seed=42):
    """Draw i.i.d. Boltzmann samples on the native tabulated periodic grid."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.softmax(-grid.energies.double() / kT, dim=0)
    indices = torch.multinomial(weights, n_samples, replacement=True, generator=generator)
    return wrap_angles(grid.angles[indices])


@torch.no_grad()
def surrogate_boltzmann_samples(model, grid, n_samples, *, kT, seed=42):
    """Draw i.i.d. Boltzmann samples from exp(-U_theta / kT) on the native periodic grid."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.softmax(-evaluate_grid_energies(model, grid) / kT, dim=0)
    indices = torch.multinomial(weights, n_samples, replacement=True, generator=generator)
    return wrap_angles(grid.angles[indices])


def basin_percentages(samples_np, basin_labels, n_basins):
    """Return rounded per-basin percentages via nearest periodic grid-cell lookup."""
    i_phi, i_psi = nearest_cell_indices(samples_np, basin_labels.shape)
    ids = basin_labels[i_phi, i_psi]
    return [round(100.0 * float((ids == k).mean()), 2) for k in range(n_basins)]


def merge_shallow_basins(energy, centers, labels, min_barrier):
    """Merge shallow local minima whose escape barrier to a neighbor is below min_barrier."""
    labels_2d = labels.reshape(energy.shape).copy()
    flat_energy = energy.ravel()
    active = list(range(len(centers)))
    center_idx = {k: int(centers[k]) for k in active}
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while len(active) > 1:
        pass_height = {}
        for di, dj in neighbors:
            neighbor_labels = np.roll(labels_2d, (di, dj), axis=(0, 1))
            neighbor_energy = np.roll(energy, (di, dj), axis=(0, 1))
            diff = labels_2d != neighbor_labels
            if not np.any(diff):
                continue
            heights = np.maximum(energy[diff], neighbor_energy[diff])
            for la, lb, val in zip(labels_2d[diff].tolist(), neighbor_labels[diff].tolist(), heights.tolist()):
                pair = (la, lb) if la < lb else (lb, la)
                prev = pass_height.get(pair)
                if prev is None or val < prev:
                    pass_height[pair] = val
        best_merge = None
        for (la, lb), saddle in pass_height.items():
            ua, ub = flat_energy[center_idx[la]], flat_energy[center_idx[lb]]
            if ua > ub or (ua == ub and center_idx[la] > center_idx[lb]):
                shallow, deep, u_shallow = la, lb, ua
            else:
                shallow, deep, u_shallow = lb, la, ub
            barrier = saddle - u_shallow
            if barrier < min_barrier and (best_merge is None or barrier < best_merge[0]):
                best_merge = (barrier, shallow, deep)
        if best_merge is None:
            break
        _, shallow, deep = best_merge
        labels_2d[labels_2d == shallow] = deep
        active.remove(shallow)
    new_centers = np.array([center_idx[k] for k in active], dtype=centers.dtype)
    remap = np.empty(len(centers), dtype=labels.dtype)
    for new_id, old_id in enumerate(active):
        remap[old_id] = new_id
    return new_centers, remap[labels_2d.ravel()]


def find_downhill_basins(energy, phi_spacing, psi_spacing, *, min_barrier=0.0):
    """Assign grid cells by steepest downhill flow with periodic neighbors."""
    index = np.arange(energy.size).reshape(energy.shape)
    best_slope = np.zeros_like(energy)
    parent = index.copy()
    for di, dj in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        neighbor = np.roll(index, (di, dj), axis=(0, 1))
        slope = (energy - np.roll(energy, (di, dj), axis=(0, 1))) / math.hypot(di * phi_spacing, dj * psi_spacing)
        select = (slope > best_slope) | ((slope == best_slope) & (neighbor < parent))
        best_slope[select] = slope[select]
        parent[select] = neighbor[select]
    parent = parent.ravel()
    roots = parent[parent]
    while not np.array_equal(parent, roots):
        parent, roots = roots, roots[roots]
    centers, labels = np.unique(roots, return_inverse=True)
    if min_barrier > 0:
        centers, labels = merge_shallow_basins(energy, centers, labels, min_barrier)
    return centers, labels


def boltzmann_weights(energies, kT):
    """Return normalized Boltzmann probabilities exp(-U / kT) / Z for an energy array."""
    scaled = np.asarray(energies, dtype=np.float64) / kT
    probs = np.exp(-(scaled - scaled.min()))
    return probs / probs.sum()


def boltzmann_grid_distribution(model, *, kT=1.0, bins=89):
    """Evaluate normalized Boltzmann probabilities on a native periodic angular grid."""
    validate_kT(kT)
    centers = -np.pi + np.arange(bins) * (2 * np.pi / bins)
    phi, psi = np.meshgrid(centers, centers, indexing="ij")
    points = torch.from_numpy(np.column_stack([phi.ravel(), psi.ravel()])).float()
    with torch.no_grad():
        energies = model(points).double().cpu().numpy().reshape(bins, bins)
    return boltzmann_weights(energies, kT)


def tabulated_grid_distribution(grid, *, kT=RT_300K):
    """Return normalized Boltzmann probabilities on the native tabulated periodic grid."""
    validate_kT(kT)
    return boltzmann_weights(grid.energies.reshape(grid.shape).double().cpu().numpy(), kT)


@torch.no_grad()
def equilibrium_diagnostics(model, grid, result, *, min_barrier=1.0, kT=1.0):
    """Compare snapshot and cumulative fractions with surrogate Boltzmann quadrature.

    Basins are obtained by steepest downhill descent on the tabulated periodic grid,
    merging shallow minima below min_barrier (in k_B T); reference Boltzmann weights
    integrate exp(-U_theta / kT) over those basins, sorted by decreasing weight.
    """
    validate_kT(kT)
    energies = evaluate_grid_energies(model, grid)
    spacing = tuple(2 * math.pi / n for n in grid.shape)
    tabulated_grid = grid.energies.reshape(grid.shape)  # (n_phi, n_psi)
    centers, labels = find_downhill_basins(tabulated_grid.cpu().numpy(), *spacing, min_barrier=min_barrier * kT)
    labels = torch.from_numpy(labels).long()
    n_basins = len(centers)
    weights = torch.bincount(labels, weights=torch.softmax(-energies / kT, dim=0), minlength=n_basins)
    order = weights.argsort(descending=True, stable=True)
    weights = weights[order]
    labels = order.argsort()[labels].reshape(grid.shape)  # (n_phi, n_psi)
    centers = grid.angles[torch.from_numpy(centers)[order]]
    origin = tuple(float(v) for v in grid.angles[0].tolist())

    def assign(samples):
        i_phi, i_psi = nearest_cell_indices(samples, grid.shape, origin=origin)
        return labels[i_phi, i_psi]

    sampled_basins = assign(result.rounds)
    counts = torch.stack([torch.bincount(row, minlength=n_basins) for row in sampled_basins])
    n_rounds, n_chains = sampled_basins.shape
    rounds = torch.arange(1, n_rounds + 1)
    cumulative = counts.cumsum(0).double() / (rounds[:, None] * n_chains)
    return {
        "basin_centers": centers,
        "basin_labels": labels,
        "boltzmann_weights": weights,
        "round_fractions": counts.double() / n_chains,
        "cumulative_fractions": cumulative,
        "langevin_steps": result.burn_in + rounds * result.steps_per_round,
        "initial_fractions": torch.bincount(assign(result.initial), minlength=n_basins).double() / n_chains,
    }
