"""Overdamped Langevin dynamics and replica-exchange Langevin dynamics (RELD) on the 2-torus."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from diffusion.denoiser import mod_pi
from diffusion.sde import euler_maruyama_step

wrap_angles = mod_pi
RT_300K = 8.314462618e-3 * 300.0  # k_B T at 300 K in kJ/mol (2.4943387854)


def validate_kT(kT):
    """Ensure thermal energy scale k_B T is strictly positive."""
    if kT <= 0:
        raise ValueError("kT must be positive.")


def get_model_device_dtype(model, fallback):
    """Infer floating-point (device, dtype) from a module's parameters/buffers."""
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.is_floating_point():
            return tensor.device, tensor.dtype
    return fallback.device, fallback.dtype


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


def uniform_grid_initial_positions(side=128):
    """Return a deterministic ``side x side`` grid of angle pairs in [-pi, pi)^2."""
    axis = torch.linspace(-math.pi, math.pi, side + 1)[:-1]
    return torch.cartesian_prod(axis, axis)


@torch.no_grad()
def sample_langevin(model, *, n_chains=256, n_rounds=5, steps_per_round=1000, dt=0.0005, kT=1.0, seed=42, initial=None, burn_in=0):
    """Overdamped Euler–Maruyama with drift -grad U / kT and noise sqrt(2 dt), on the torus.

    Convention: ``n_chains, n_rounds, steps_per_round >= 1``, ``burn_in >= 0``,
    ``dt > 0``, ``kT > 0``, and optional ``initial`` holds finite ``(n_chains, 2)`` angles in radians.
    """
    validate_kT(kT)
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
):
    """Run parallel tempering overdamped Langevin dynamics on the torus and return T_0 snapshots."""
    validate_kT(kT)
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

    x = torch.rand((n_chains, n_replicas, 2), generator=generator, device=device, dtype=dtype) * (2 * math.pi) - math.pi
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
                    x[accept, k], x[accept, k + 1] = x[accept, k + 1].clone(), x[accept, k].clone()
                    energies[accept, k], energies[accept, k + 1] = energies[accept, k + 1].clone(), energies[accept, k].clone()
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
