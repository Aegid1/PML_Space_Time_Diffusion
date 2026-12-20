"""Training loops for both model types.

- Score model (Milestone 1, Müller–Brown): denoising score matching with the linear-beta VP schedule.
- Denoiser (Milestone 2, alanine dipeptide): weighted log-SNR denoising objective with adaptive log-SNR sampling,
  from rafalkarczewski/spacetime-geometry@1cbc54f (Appendix G.3).
"""
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion.denoiser import mod_pi
from diffusion.schedules import VP, alpha_sigma
from diffusion.sde import errors, perturb

SEED = 42
T_MIN = 1e-5                    # smallest training time of the score model


# ----------------------------------------------------------------------------------------------------------------------
# Score model
# ----------------------------------------------------------------------------------------------------------------------
def score_matching_loss(batch, ts, model, vp):
    """Mean squared denoising score-matching residual noise + sigma * score."""
    x_t, noise, std = perturb(ts, vp, batch.reshape(len(batch), -1))
    return torch.mean(errors(noise, model(x_t, ts), std) ** 2)


def train_score_loop(data, epochs, batch_size, model, optimizer, vp=None):
    """Train the Milestone-1 energy-based score model with denoising score matching."""
    vp = vp or VP()
    losses = []
    parameter = next(model.parameters())
    train_loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    for _ in tqdm(range(epochs)):
        model.train()
        epoch_loss, n_values = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device=parameter.device, dtype=parameter.dtype)
            optimizer.zero_grad()
            ts = torch.rand(len(batch), 1, device=batch.device, dtype=batch.dtype) * (1 - T_MIN) + T_MIN
            loss = score_matching_loss(batch, ts, model, vp)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.numel()        # partial batches are weighted by their size
            n_values += batch.numel()
        losses.append(epoch_loss / n_values)
    return {"train": losses}


# ----------------------------------------------------------------------------------------------------------------------
# Denoiser
# ----------------------------------------------------------------------------------------------------------------------
# Source: spacetime-geometry@1cbc54f (molecular_experiments/diffusion_model_training.ipynb)
def denoising_weight(l):
    """Appendix G.3 log-SNR loss weight ``sqrt(sigmoid(l + 2))``."""
    return torch.sigmoid(l + 2).sqrt()


def noisy_sample(clean, lam, noise):
    alpha, sigma = alpha_sigma(lam)
    return alpha.reshape(-1, 1) * clean + sigma.reshape(-1, 1) * noise


def weighted_denoising_error(model, clean, lam, noise):
    """Return per-sample weighted squared Euclidean denoising errors."""
    noisy = noisy_sample(clean, lam, noise)
    pred = model(noisy, lam)
    return denoising_weight(lam) * (pred - clean).square().sum(dim=-1)


def edm_denoising_error(model, clean, lam, noise):
    """Return per-sample EDM-preconditioned denoising errors weighted by ``c_out(lam)**-2``."""
    noisy = noisy_sample(clean, lam, noise)
    c_in, c_skip, c_out = model.scalings(lam)
    target = (clean - c_skip.reshape(-1, 1) * noisy) / c_out.reshape(-1, 1)
    pred = model.raw_net(c_in.reshape(-1, 1) * noisy, lam)
    return (pred - target).square().sum(dim=-1)


def train_loop(
    data,
    loss_fn,
    epochs,
    batch_size,
    model,
    optimizer,
    *,
    seed=SEED,
    schedule_warmup=100,
    schedule_interval=10,
    adaptive_schedule=True,
    scheduler=None,
):
    """Train a denoiser with adaptive or uniform log-SNR sampling."""
    losses = []
    parameter = next(model.parameters())
    schedule = model.noise_schedule
    loader_rng = torch.Generator().manual_seed(seed)
    train_rng = torch.Generator(device=parameter.device).manual_seed(seed)
    train_loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=loader_rng)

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

    return {"train": losses}
