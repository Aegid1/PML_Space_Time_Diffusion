"""Weighted and EDM log-SNR denoising objectives and unified training loop.

Implements the Appendix G.3 denoising loss weight and adaptive log-SNR updates
from rafalkarczewski/spacetime-geometry@1cbc54f as well as EDM-preconditioned
training inside the Milestone 1 epoch-based ``train_loop`` structure.
"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.model import mod_pi
from model.vp import alpha_sigma

SEED = 42


# Source: spacetime-geometry@1cbc54f (molecular_experiments/diffusion_model_training.ipynb)
def denoising_weight(l):
    """Appendix G.3 log-SNR loss weight ``sqrt(sigmoid(l + 2))``."""
    return torch.sigmoid(l + 2).sqrt()


def _noisy_sample(clean, lam, noise):
    alpha, sigma = alpha_sigma(lam)
    return alpha.reshape(-1, 1) * clean + sigma.reshape(-1, 1) * noise


def weighted_denoising_error(model, clean, lam, noise):
    """Return per-sample weighted squared Euclidean denoising errors."""
    noisy = _noisy_sample(clean, lam, noise)
    pred = model(noisy, lam)
    return denoising_weight(lam) * (pred - clean).square().sum(dim=-1)


def edm_denoising_error(model, clean, lam, noise):
    """Return per-sample EDM-preconditioned denoising errors weighted by ``c_out(lam)**-2``."""
    noisy = _noisy_sample(clean, lam, noise)
    c_in, c_skip, c_out = model.scalings(lam)
    target = (clean - c_skip.reshape(-1, 1) * noisy) / c_out.reshape(-1, 1)
    pred = model.raw_net(c_in.reshape(-1, 1) * noisy, lam)
    return (pred - target).square().sum(dim=-1)


def train_loop(
    data,
    loss_fn,
    epochs,
    BS,
    model,
    optimizer,
    validation_data=None,
    *,
    seed=SEED,
    schedule_warmup=100,
    schedule_interval=10,
    adaptive_schedule=True,
    scheduler=None,
):
    """Train from datasets or tensors with adaptive or uniform log-SNR sampling and fixed-noise validation.

    Convention: ``data`` and optional ``validation_data`` yield finite ``(B, 2)``
    angle tensors in radians; ``epochs, BS, schedule_interval >= 1`` and
    ``schedule_warmup >= 0``.
    """
    losses, validation_losses = [], []
    parameter = next(model.parameters())
    schedule = model.noise_schedule
    loader_rng = torch.Generator().manual_seed(seed)
    train_rng = torch.Generator(device=parameter.device).manual_seed(seed)
    train_loader = data if isinstance(data, DataLoader) else DataLoader(data, batch_size=BS, shuffle=True, drop_last=False, generator=loader_rng)
    validation_loader = None if validation_data is None else validation_data if isinstance(validation_data, DataLoader) else DataLoader(validation_data, batch_size=BS, shuffle=False)

    step = 0
    for _ in tqdm(range(epochs)):
        model.train()
        epoch_loss, n_samples = 0.0, 0
        for batch in train_loader:
            batch = mod_pi(batch.to(device=parameter.device, dtype=parameter.dtype))
            optimizer.zero_grad()
            if adaptive_schedule:
                lam, importance = schedule.sample(len(batch), generator=train_rng)
            else:
                lam, importance = schedule.uniform(len(batch), generator=train_rng), 1.0
            noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=train_rng)
            loss = (loss_fn(model, batch, lam, noise) * importance).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
            n_samples += len(batch)

            if adaptive_schedule and step > schedule_warmup and step % schedule_interval == 0:
                with torch.no_grad():
                    probe_lam = schedule.uniform(len(batch), generator=train_rng)
                    probe_noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=train_rng)
                    schedule.update(probe_lam, loss_fn(model, batch, probe_lam, probe_noise))
            step += 1

        if scheduler is not None:
            scheduler.step()
        losses.append(epoch_loss / n_samples)
        if validation_loader is None:
            continue

        model.eval()
        # Reuse the same validation log-SNRs and noise each epoch.
        validation_rng = torch.Generator(device=parameter.device).manual_seed(seed + 1)
        validation_loss, n_samples = 0.0, 0
        with torch.no_grad():
            for batch in validation_loader:
                batch = mod_pi(batch.to(device=parameter.device, dtype=parameter.dtype))
                val_lam = schedule.uniform(len(batch), generator=validation_rng)
                val_noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=validation_rng)
                validation_loss += loss_fn(model, batch, val_lam, val_noise).sum().item()
                n_samples += len(batch)
        validation_losses.append(validation_loss / n_samples)

    model.train()
    return {"train": losses, "validation": validation_losses}
