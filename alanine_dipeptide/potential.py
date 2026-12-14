"""Periodic energy fitting and equilibrium sampling in (phi, psi) radians."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch
from torch import nn

from mueller_brown.metrics import probability_metrics
from diffusion.denoiser import mod_pi
from diffusion.sde import euler_maruyama_step

wrap_angles = mod_pi
RT_300K = 8.314462618e-3 * 300.0  # k_B T at 300 K in kJ/mol (2.4943387854)


def _validate_kT(kT):
    """Ensure thermal energy scale k_B T is strictly positive."""
    if kT <= 0:
        raise ValueError("kT must be positive.")


# Upstream line references use this pinned molecular_experiments directory:
# https://github.com/rafalkarczewski/spacetime-geometry/tree/1cbc54f2ae59b28bb2d6bc799a2c7b475d395cbb/molecular_experiments


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py)
# Minimal extension: accepts optional input_dim (default 2) for periodic Fourier features.
class PotentialModel(nn.Module):
    """Fully connected neural network used to approximate the potential function."""

    def __init__(self, hidden_sizes, input_dim: int = 2):
        super().__init__()
        dims = [(input_dim, hidden_sizes[0])] + [
            (hidden_sizes[i], hidden_sizes[i + 1])
            for i in range(len(hidden_sizes) - 1)
        ]
        self.layers = [
            nn.Sequential(nn.Linear(dim[0], dim[1]), nn.SiLU())
            for dim in dims
        ] + [nn.Linear(hidden_sizes[-1], 1)]
        self.layers = nn.ModuleList(self.layers)

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        return out


class EnergyMLP(nn.Module):
    """Smooth potential with a scalar output for each (phi, psi) angle pair."""

    def __init__(self, hidden_sizes=(64, 64)):
        """Convention: nonempty positive ``hidden_sizes``."""
        super().__init__()
        self.hidden_sizes = tuple(hidden_sizes)
        # Reuse upstream PotentialModel with raw 2D (phi, psi) coordinates.
        self.network = PotentialModel(self.hidden_sizes, input_dim=2)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Map legacy flat nn.Sequential checkpoints (network.{0,2,4}.*) into PotentialModel.layers.
        if f"{prefix}network.0.weight" in state_dict and f"{prefix}network.layers.0.0.weight" not in state_dict:
            n_hidden = len(self.hidden_sizes)
            for idx in range(n_hidden):
                for param in ("weight", "bias"):
                    old = f"{prefix}network.{2 * idx}.{param}"
                    if old in state_dict:
                        state_dict[f"{prefix}network.layers.{idx}.0.{param}"] = state_dict.pop(old)
            for param in ("weight", "bias"):
                old = f"{prefix}network.{2 * n_hidden}.{param}"
                if old in state_dict:
                    state_dict[f"{prefix}network.layers.{n_hidden}.{param}"] = state_dict.pop(old)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)  # (*batch,)


def fit_energy_surrogate(grid, *, model=None, epochs=8192, batch_size=None, lr=1e-3, validation_fraction=0.0, seed=42, device="cpu"):
    """Fit on actual tabulated nodes, with a reproducible held-out subset.

    Convention: ``epochs >= 1``, optional ``batch_size >= 1``, ``lr > 0``, and ``0 <= validation_fraction < 1``.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = EnergyMLP() if model is None else model
    model.to(device)
    device, dtype = get_model_device_dtype(model, grid.angles)
    generator = torch.Generator().manual_seed(seed)
    n = len(grid.angles)
    n_validation = min(n - 1, max(1, round(n * validation_fraction))) if validation_fraction else 0
    order = torch.randperm(n, generator=generator)
    validation, training = order[:n_validation], order[n_validation:]
    angles = grid.angles.to(device=device, dtype=dtype)
    targets = grid.energies.to(device=device, dtype=dtype)
    train_angles = angles[training]
    train_targets = targets[training]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {
        "train": [],
        "validation": [],
        "n_train": len(training),
        "n_validation": len(validation),
        "training_energy_evaluations": len(training) * epochs,
        "validation_energy_evaluations": len(validation) * epochs,
        "validation_indices": validation.tolist(),
    }
    # Upstream energy_function_approximation.ipynb#L154-L173: full-batch Adam and energy MSE.
    for _ in range(epochs):
        model.train()
        if batch_size is None:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(train_angles) - train_targets).square().mean()
            loss.backward()
            optimizer.step()
            history["train"].append(loss.item())
        else:
            train_indices = training[torch.randperm(len(training), generator=generator)]
            squared_error = targets.new_zeros(())
            for idx in train_indices.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(angles[idx]) - targets[idx]).square().mean()
                loss.backward()
                optimizer.step()
                squared_error += loss.detach() * len(idx)
            history["train"].append((squared_error / len(training)).item())
        model.eval()
        if n_validation:
            with torch.no_grad():
                history["validation"].append((model(angles[validation]) - targets[validation]).square().mean().item())
    return model, history


def get_model_device_dtype(model, fallback):
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.is_floating_point():
            return tensor.device, tensor.dtype
    return fallback.device, fallback.dtype


@torch.no_grad()
def energy_fit_diagnostics(model, grid, *, validation_indices=None):
    """Return full-grid residuals and separate metrics for held-out nodes."""
    device, dtype = get_model_device_dtype(model, grid.angles)
    prediction = model(grid.angles.to(device=device, dtype=dtype)).cpu()
    residual = prediction - grid.energies
    abs_error = residual.abs()
    max_index = int(abs_error.argmax())
    diagnostics = {
        "prediction": prediction,
        "residual": residual,
        "rmse": residual.square().mean().sqrt().item(),
        "mae": abs_error.mean().item(),
        "max_abs_error": abs_error[max_index].item(),
        "max_error_angles": grid.angles[max_index].tolist(),
    }
    if validation_indices is not None and len(validation_indices):
        heldout = residual[validation_indices]
        diagnostics["validation_rmse"] = heldout.square().mean().sqrt().item()
        diagnostics["validation_mae"] = heldout.abs().mean().item()
    return diagnostics


@dataclass(frozen=True)
class LangevinResult:
    """CPU snapshots of independent chains, once per saved round."""

    rounds: torch.Tensor
    initial: torch.Tensor
    energy_evaluations: int
    steps_per_round: int
    burn_in: int

    @property
    def samples(self):
        return self.rounds.reshape(-1, 2)  # (n_rounds * n_chains, 2)


@dataclass(frozen=True)
class ParallelTemperingResult(LangevinResult):
    """Cold-replica snapshots and exchange diagnostics from parallel tempering."""

    temperatures: torch.Tensor
    swap_acceptance_rates: torch.Tensor
    n_replicas: int


def evaluate_grid_energies(model, grid):
    # Convention: model evaluates to finite energies across grid.angles.
    device, dtype = get_model_device_dtype(model, grid.angles)
    return model(grid.angles.to(device=device, dtype=dtype)).cpu().double()


def uniform_grid_initial_positions(side=128):
    """Return a deterministic ``side x side`` grid of angle pairs in [-pi, pi)^2."""
    axis = torch.linspace(-math.pi, math.pi, side + 1)[:-1]
    return torch.cartesian_prod(axis, axis)


@torch.no_grad()
def boltzmann_initial_positions(model, grid, *, n_chains, kT=1.0, seed=42):
    """Draw independent approximate equilibrium starts by periodic grid quadrature.

    Draw each cell with mass proportional to exp(-U / kT) at its center, then
    jitter within it. Run Langevin with a separate seed to relax off the grid.
    Convention: ``n_chains >= 1``, ``kT > 0``.
    """
    _validate_kT(kT)
    energies = evaluate_grid_energies(model, grid)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.multinomial(torch.softmax(-energies / kT, dim=0), n_chains, replacement=True, generator=generator)
    centers = grid.angles[indices]
    spacing = centers.new_tensor([2 * math.pi / n for n in grid.shape])
    jitter = torch.rand(centers.shape, generator=generator, dtype=centers.dtype) - 0.5
    return wrap_angles(centers + jitter * spacing)


@torch.no_grad()
def sample_langevin(model, *, n_chains=256, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=1.0, seed=42, initial=None, burn_in=0):
    """Overdamped Euler–Maruyama with drift -∇U/kT and noise √(2 dt), on the torus.

    Convention: ``n_chains, n_rounds, steps_per_round >= 1``, ``burn_in >= 0``,
    ``dt > 0``, ``kT > 0``, and optional ``initial`` holds finite ``(n_chains, 2)`` angles in radians.
    """
    _validate_kT(kT)
    device, dtype = get_model_device_dtype(model, torch.empty(0))
    generator = torch.Generator(device=device).manual_seed(seed)
    if initial is None:
        x = torch.rand((n_chains, 2), generator=generator, device=device, dtype=dtype) * (2 * math.pi) - math.pi
    else:
        x = wrap_angles(torch.as_tensor(initial, device=device, dtype=dtype))
    starting_points = x.cpu()
    snapshots = []
    diffusion = math.sqrt(2.0)
    n_steps = burn_in + n_rounds * steps_per_round
    # Upstream diffusion_model_training.ipynb#L68-L89 applies Euler-Maruyama without
    # thermal scaling (kT=1); dividing -grad U by kT restores physical Boltzmann units.
    for step in range(1, n_steps + 1):
        with torch.enable_grad():
            inputs = x.detach().requires_grad_(True)
            gradient, = torch.autograd.grad(model(inputs).sum(), inputs)
        x_next, _ = euler_maruyama_step(x, -gradient / kT, diffusion, dt, generator=generator)
        x = wrap_angles(x_next)
        if step > burn_in and (step - burn_in) % steps_per_round == 0:
            snapshots.append(x.cpu())
    if not torch.isfinite(x).all():
        raise FloatingPointError("Langevin dynamics produced nonfinite angles.")
    return LangevinResult(torch.stack(snapshots), starting_points, n_steps * len(x), steps_per_round, burn_in)


@torch.no_grad()
def sample_parallel_tempering(
    model,
    *,
    n_chains=256,
    n_replicas=8,
    n_rounds=320,
    steps_per_round=32,
    burn_in=4800,
    dt=0.0005,
    max_dt=0.005,
    kT=RT_300K,
    max_temp_ratio=12.0,
    swap_every=2,
    seed=42,
    initial=None,
):
    """Run parallel tempering overdamped Langevin dynamics on the torus and return T_0 snapshots."""
    _validate_kT(kT)
    if n_chains < 1 or n_rounds < 1 or steps_per_round < 1 or burn_in < 0:
        raise ValueError("n_chains, n_rounds, steps_per_round must be >= 1 and burn_in >= 0.")
    if n_replicas < 2 or max_temp_ratio <= 1.0 or swap_every < 1 or dt <= 0 or max_dt < dt:
        raise ValueError("Invalid parallel tempering parameters.")

    device, dtype = get_model_device_dtype(model, torch.empty(0))
    generator = torch.Generator(device=device).manual_seed(seed)
    kT_vec = torch.tensor(
        [kT * (max_temp_ratio ** (k / (n_replicas - 1))) for k in range(n_replicas)],
        device=device,
        dtype=dtype,
    )
    inv_kT = 1.0 / kT_vec
    dt_vec = torch.clamp(dt * (kT_vec / kT), max=max_dt)
    noise_scale = torch.sqrt(2.0 * dt_vec)

    if initial is None:
        x = torch.rand((n_chains, n_replicas, 2), generator=generator, device=device, dtype=dtype) * (2 * math.pi) - math.pi
    else:
        x = wrap_angles(torch.as_tensor(initial, device=device, dtype=dtype))
        if x.shape != (n_chains, n_replicas, 2):
            raise ValueError(f"Expected initial shape {(n_chains, n_replicas, 2)}, got {tuple(x.shape)}.")
    starting_points = x[:, 0, :].cpu()

    swap_attempts = np.zeros(n_replicas - 1, dtype=np.int64)
    swap_accepts = np.zeros(n_replicas - 1, dtype=np.int64)
    swap_parity = 0
    snapshots = []
    n_steps = burn_in + n_rounds * steps_per_round

    for step in range(1, n_steps + 1):
        flat_x = x.reshape(n_chains * n_replicas, 2)
        with torch.enable_grad():
            inputs = flat_x.detach().requires_grad_(True)
            grad_flat, = torch.autograd.grad(model(inputs).sum(), inputs)
        grad = grad_flat.reshape(n_chains, n_replicas, 2)
        drift = -grad / kT_vec[None, :, None]
        noise = torch.randn(x.shape, generator=generator, device=device, dtype=dtype)
        x = wrap_angles(x + dt_vec[None, :, None] * drift + noise_scale[None, :, None] * noise)

        if step % swap_every == 0:
            energies = model(x.reshape(n_chains * n_replicas, 2)).reshape(n_chains, n_replicas)
            for k in range(swap_parity, n_replicas - 1, 2):
                log_alpha = (inv_kT[k] - inv_kT[k + 1]) * (energies[:, k] - energies[:, k + 1])
                u = torch.rand((n_chains,), generator=generator, device=device, dtype=dtype)
                accept = torch.log(u) < log_alpha
                swap_attempts[k] += n_chains
                swap_accepts[k] += int(accept.sum().item())
                if accept.any():
                    xk = x[accept, k].clone()
                    x[accept, k] = x[accept, k + 1]
                    x[accept, k + 1] = xk
                    ek = energies[accept, k].clone()
                    energies[accept, k] = energies[accept, k + 1]
                    energies[accept, k + 1] = ek
            swap_parity = 1 - swap_parity

        if step > burn_in and (step - burn_in) % steps_per_round == 0:
            snapshots.append(x[:, 0, :].cpu())

    if not torch.isfinite(x).all():
        raise FloatingPointError("Parallel tempering Langevin dynamics produced nonfinite angles.")
    return ParallelTemperingResult(
        rounds=torch.stack(snapshots),
        initial=starting_points,
        energy_evaluations=n_steps * n_chains * n_replicas,
        steps_per_round=steps_per_round,
        burn_in=burn_in,
        temperatures=kT_vec.cpu(),
        swap_acceptance_rates=torch.tensor(swap_accepts / np.maximum(swap_attempts, 1), dtype=torch.float64),
        n_replicas=n_replicas,
    )


def _merge_shallow_basins(energy, centers, labels, min_barrier):
    """Merge shallow local minima whose escape barrier to a neighbor is below min_barrier."""
    labels_2d = labels.reshape(energy.shape).copy()
    flat_energy = energy.ravel()
    active = list(range(len(centers)))
    center_idx = {k: int(centers[k]) for k in active}
    while len(active) > 1:
        pass_height = {}
        for di, dj in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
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
        centers, labels = _merge_shallow_basins(energy, centers, labels, min_barrier)
    return centers, labels


def boltzmann_grid_distribution(model, *, kT=1.0, bins=60):
    """Evaluate normalized Boltzmann probabilities at midpoint centers of a periodic grid."""
    _validate_kT(kT)
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    phi, psi = np.meshgrid(centers, centers, indexing="ij")
    points = torch.from_numpy(np.column_stack([phi.ravel(), psi.ravel()])).float()
    with torch.no_grad():
        energies = model(points).double().cpu().numpy().reshape(bins, bins)
    scaled = energies / kT
    probs = np.exp(-(scaled - scaled.min()))
    return probs / probs.sum()


def tabulated_grid_distribution(grid, *, kT=RT_300K, bins=60):
    """Periodically bilinear-interpolate a tabulated energy grid to midpoint Boltzmann weights."""
    _validate_kT(kT)
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    phi, psi = np.meshgrid(centers, centers, indexing="ij")
    phi_tab = grid.phi.cpu().numpy()
    psi_tab = grid.psi.cpu().numpy()
    u_tab = grid.energies.reshape(grid.shape).double().cpu().numpy()
    interp = RegularGridInterpolator(
        (np.append(phi_tab, phi_tab[0] + 2 * np.pi), np.append(psi_tab, psi_tab[0] + 2 * np.pi)),
        np.pad(u_tab, ((0, 1), (0, 1)), mode="wrap"),
        method="linear",
    )
    phi_q = np.mod(phi - phi_tab[0], 2 * np.pi) + phi_tab[0]
    psi_q = np.mod(psi - psi_tab[0], 2 * np.pi) + psi_tab[0]
    scaled = interp(np.column_stack([phi_q.ravel(), psi_q.ravel()])).reshape(bins, bins) / kT
    probs = np.exp(-(scaled - scaled.min()))
    return probs / probs.sum()


@torch.no_grad()
def equilibrium_diagnostics(model, grid, result, *, min_barrier=1.0, kT=1.0):
    """Compare snapshot and cumulative fractions with surrogate Boltzmann quadrature.

    Basins are obtained by steepest downhill descent on the tabulated periodic grid,
    followed by merging shallow local minima with escape barrier below min_barrier (in
    k_B T) across their lowest saddle, while reference Boltzmann weights integrate
    exp(-U_theta / kT) over those basins. Each sample is assigned via its nearest
    periodic grid cell. Basin IDs are sorted by decreasing Boltzmann weight.
    """
    _validate_kT(kT)
    energies = evaluate_grid_energies(model, grid)
    spacing = tuple(2 * math.pi / n for n in grid.shape)
    tabulated_grid = grid.energies.reshape(grid.shape)  # (n_phi, n_psi)
    centers, labels = find_downhill_basins(tabulated_grid.cpu().numpy(), *spacing, min_barrier=min_barrier * kT)
    labels = torch.from_numpy(labels).long()
    n_basins = len(centers)
    # Each periodic grid cell covers the same area, which cancels on normalization.
    weights = torch.bincount(labels, weights=torch.softmax(-energies / kT, dim=0), minlength=n_basins)
    order = weights.argsort(descending=True, stable=True)
    weights = weights[order]
    labels = order.argsort()[labels].reshape(grid.shape)  # (n_phi, n_psi)
    centers = grid.angles[torch.from_numpy(centers)[order]]

    def assign(samples):
        origin = grid.angles[0].to(samples)
        step_sizes = samples.new_tensor(spacing)
        cell = torch.floor((samples - origin) / step_sizes + 0.5).long()
        return labels[cell[..., 0] % grid.shape[0], cell[..., 1] % grid.shape[1]]

    sampled_basins = assign(result.rounds)
    counts = torch.stack([torch.bincount(row, minlength=n_basins) for row in sampled_basins])
    n_rounds, n_chains = sampled_basins.shape
    rounds = torch.arange(1, n_rounds + 1)
    cumulative = counts.cumsum(0).double() / (rounds[:, None] * n_chains)
    weights_np = weights.cpu().numpy()
    round_metrics = [probability_metrics(weights_np, row.cpu().numpy()) for row in cumulative]
    cumulative_js = torch.tensor([m["js_divergence_nats"] for m in round_metrics], dtype=torch.float64)
    cumulative_pmf = torch.tensor([m["pmf_weighted_mse_kbt_squared"] for m in round_metrics], dtype=torch.float64)
    return {
        "basin_centers": centers,
        "basin_labels": labels,
        "boltzmann_weights": weights,
        "round_fractions": counts.double() / n_chains,
        "cumulative_fractions": cumulative,
        "cumulative_js_divergence": cumulative_js,
        "cumulative_pmf_mse": cumulative_pmf,
        "langevin_steps": result.burn_in + rounds * result.steps_per_round,
        "initial_fractions": torch.bincount(assign(result.initial), minlength=n_basins).double() / n_chains,
    }
