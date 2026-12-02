"""
Underdamped Langevin dynamics with the BAOAB splitting scheme, plus saving and loading of trajectories.

Reference: B. Leimkuhler, C. Matthews, "Robust and efficient configurational molecular sampling via
Langevin dynamics" (2013).
"""
import math
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import h5py
import numpy as np
import torch


@dataclass
class LangevinConfig:
    """Parameters of Langevin simulation."""
    dt: float = 0.005        # integration step size
    n_steps: int = 500_000   # number of integration steps
    kT: float = 20.0         # thermal energy k_B T
    gamma: float = 1.0       # collision rate
    mass: float = 1.0        # mass
    seed: int = 42           # seed for the randomly generated values (e.g. noise)
    save_every: int = 1      # retain every integration step by default


def langevin_integrator(x0, v0, force_fn, config, burn_in=0):
    """Integrate BAOAB; retain every save_every production step after burn-in."""
    dt, kT, gamma, mass = config.dt, config.kT, config.gamma, config.mass
    n_steps, save_every = config.n_steps, config.save_every
    include_initial = save_every == 1
    n_saved = n_steps // save_every + int(include_initial)
    batch_size = len(x0)
    samples = torch.empty((n_saved * batch_size, *x0.shape[1:]), device=x0.device, dtype=x0.dtype)
    decay = math.exp(-gamma * dt)
    noise_scale = (mass * kT * (1 - decay ** 2)) ** 0.5
    half_dt = dt / 2
    simulation_progress_factor = 0.1

    p = v0.detach().clone() * mass  # momentum
    q = x0.detach().clone()  # position
    # The final force of one BAOAB step is the first force of the next step.
    # Cache it without an autograd graph; retained samples alone occupy trajectory memory.
    force = force_fn(q).detach().clone()
    q = q.detach()
    saved = 0

    for step in range(burn_in + n_steps):

        production_step = step - burn_in
        if production_step == int(n_steps * simulation_progress_factor):
            print(f"Completed {int(simulation_progress_factor * 100)}% of the MD simulation", flush=True)
            simulation_progress_factor += 0.1

        if include_initial and step == burn_in:
            samples[:batch_size] = q
            saved = 1
        p.add_(force, alpha=half_dt)                                                                           # B
        q.add_(p, alpha=half_dt / mass)                                                                        # A
        noise = torch.randn_like(q)
        p.mul_(decay).add_(noise, alpha=noise_scale)                                                            # O
        q.add_(p, alpha=half_dt / mass)                                                                        # A
        force = force_fn(q).detach().clone()
        q = q.detach()
        p.add_(force, alpha=half_dt)                                                                           # B

        if step >= burn_in and (production_step + 1) % save_every == 0:
            samples[saved * batch_size:(saved + 1) * batch_size] = q
            saved += 1

    if include_initial and n_steps == 0:
        samples[:batch_size] = q
    return samples


def save_trajectory(path, positions, config, x0, v0, burn_in=0, burn_in_applied=False):
    """Store one 2D Müller--Brown trajectory; mark pre-applied burn-in."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    retained = positions if burn_in_applied else positions[burn_in:]
    first_step = 0 if config.save_every == 1 else config.save_every
    steps = np.arange(first_step, config.n_steps + 1, config.save_every, dtype=np.int64)
    steps = steps + burn_in if burn_in_applied else steps[burn_in:]
    with h5py.File(path, "w") as file:
        file.create_dataset("coordinates", data=retained.detach().cpu().numpy().astype(np.float32))
        file.create_dataset("integration_steps", data=steps)
        for key, value in asdict(config).items():
            file.attrs[key] = value
        file.attrs["x0"] = x0.detach().numpy().reshape(-1)
        file.attrs["v0"] = v0.detach().numpy().reshape(-1)
        file.attrs["burn_in"] = burn_in
        file.attrs["burn_in_applied"] = burn_in_applied


def load_trajectory(path):
    """Load one 2D Müller--Brown trajectory and its simulation parameters."""
    with h5py.File(path, "r") as file:
        positions = torch.from_numpy(file["coordinates"][:])
        attrs = dict(file.attrs)

    x0 = torch.from_numpy(attrs.pop("x0")).reshape(1, 2)
    v0 = torch.from_numpy(attrs.pop("v0")).reshape(1, 2)
    burn_in = int(attrs.pop("burn_in"))
    config_fields = {field.name for field in fields(LangevinConfig)}
    config = LangevinConfig(**{key: value.item() if hasattr(value, "item") else value for key, value in attrs.items() if key in config_fields})   # numpy -> python types
    return positions, config, x0, v0, burn_in
