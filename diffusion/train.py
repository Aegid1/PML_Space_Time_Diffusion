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


def _loader(data, batch_size, shuffle, generator=None):
    if data is None or isinstance(data, DataLoader):
        return data
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, drop_last=False, generator=generator)


# ----------------------------------------------------------------------------------------------------------------------
# Score model
# ----------------------------------------------------------------------------------------------------------------------
def score_matching_loss(batch, ts, model, vp=VP()):
    """Mean squared denoising score-matching residual noise + sigma * score."""
    x_t, noise, std = perturb(ts, vp, batch.reshape(len(batch), -1))
    return torch.mean(errors(noise, model(x_t, ts), std) ** 2)


def train_score_loop(data, epochs, batch_size, model, optimizer, validation_data=None, vp=VP()):
    """Train from lazy datasets or tensors; validation uses fixed times and noise every epoch."""
    losses, validation_losses = [], []
    parameter = next(model.parameters())
    train_loader = _loader(data, batch_size, shuffle=True)
    validation_loader = _loader(validation_data, batch_size, shuffle=False)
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
        if validation_loader is None:
            continue

        model.eval()
        rng = torch.Generator(device=parameter.device).manual_seed(SEED + 1)
        validation_loss, n_values = 0.0, 0
        for batch in validation_loader:
            batch = batch.to(device=parameter.device, dtype=parameter.dtype).reshape(len(batch), -1)
            t = torch.rand(len(batch), 1, device=batch.device, dtype=batch.dtype, generator=rng) * (1 - T_MIN) + T_MIN
            noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=rng)
            x_t, noise, std = perturb(t, vp, batch, noise=noise)
            with torch.enable_grad():                        # the energy-based score needs input gradients
                score = model(x_t.detach(), t, create_graph=False)
            loss = torch.mean(errors(noise, score, std) ** 2)
            validation_loss += loss.item() * batch.numel()
            n_values += batch.numel()
        validation_losses.append(validation_loss / n_values)
    model.train()
    return {"train": losses, "validation": validation_losses}


# ----------------------------------------------------------------------------------------------------------------------
# Denoiser
# ----------------------------------------------------------------------------------------------------------------------
# Source: spacetime-geometry@1cbc54f (molecular_experiments/diffusion_model_training.ipynb)
def denoising_weight(lam):
    """Appendix G.3 log-SNR loss weight sqrt(sigmoid(lam + 2))."""
    return torch.sigmoid(lam + 2).sqrt()


def weighted_denoising_error(model, clean, lam, noise):
    """Per-sample weighted squared Euclidean denoising errors."""
    alpha, sigma = alpha_sigma(lam)
    noisy = alpha.reshape(-1, 1) * clean + sigma.reshape(-1, 1) * noise
    return denoising_weight(lam) * (model(noisy, lam) - clean).square().sum(dim=-1)


def train_denoiser_loop(data, loss_fn, epochs, batch_size, model, optimizer, validation_data=None, *,
                        seed=SEED, schedule_warmup=100, schedule_interval=10):
    """Train with adaptive log-SNR sampling and fixed-noise validation. Data: finite (B, 2) angles in radians."""
    losses, validation_losses = [], []
    parameter = next(model.parameters())
    schedule = model.noise_schedule
    train_rng = torch.Generator(device=parameter.device).manual_seed(seed)
    train_loader = _loader(data, batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    validation_loader = _loader(validation_data, batch_size, shuffle=False)

    step = 0
    for _ in tqdm(range(epochs)):
        model.train()
        epoch_loss, n_samples = 0.0, 0
        for batch in train_loader:
            batch = mod_pi(batch.to(device=parameter.device, dtype=parameter.dtype))
            optimizer.zero_grad()
            lam, importance = schedule.sample(len(batch), generator=train_rng)
            noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=train_rng)
            loss = (loss_fn(model, batch, lam, noise) * importance).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
            n_samples += len(batch)
            if step > schedule_warmup and step % schedule_interval == 0:
                with torch.no_grad():
                    probe_lam = schedule.uniform(len(batch), generator=train_rng)
                    probe_noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=train_rng)
                    schedule.update(probe_lam, loss_fn(model, batch, probe_lam, probe_noise))
            step += 1
        losses.append(epoch_loss / n_samples)
        if validation_loader is None:
            continue

        model.eval()
        rng = torch.Generator(device=parameter.device).manual_seed(seed + 1)
        validation_loss, n_samples = 0.0, 0
        with torch.no_grad():
            for batch in validation_loader:
                batch = mod_pi(batch.to(device=parameter.device, dtype=parameter.dtype))
                lam = schedule.uniform(len(batch), generator=rng)
                noise = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=rng)
                validation_loss += loss_fn(model, batch, lam, noise).sum().item()
                n_samples += len(batch)
        validation_losses.append(validation_loss / n_samples)
    model.train()
    return {"train": losses, "validation": validation_losses}
