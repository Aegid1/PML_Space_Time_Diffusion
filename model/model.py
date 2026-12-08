"""VP denoiser architecture and adaptive log-SNR proposal for dihedral angles.

Reuses mod_pi, SinusoidalEmbedding, Block, and ImportanceSampler from
rafalkarczewski/spacetime-geometry@1cbc54f alongside DDPM helpers from
noegroup/ScoreMD@149b1ec (via model.vp).
"""

import math

import torch
from torch import nn

from model.vp import alpha_sigma, ddpm_posterior, gaussian_perturbation


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py)
def mod_pi(x):
    """Modulo pi. Required because the energy function is defined on a torus."""
    return (x + math.pi).remainder(2 * math.pi) - math.pi


# Source: spacetime-geometry@1cbc54f (molecular_experiments/positional_embeddings.py)
# Minimal adaptation: computes frequencies on (x.device, x.dtype) and broadcasts over arbitrary leading dimensions.
class SinusoidalEmbedding(nn.Module):
    def __init__(self, size: int, scale: float = 1.0):
        super().__init__()
        self.size = size
        self.scale = scale

    def forward(self, x: torch.Tensor):
        x = x * self.scale
        half_size = self.size // 2
        emb = math.log(10000.0) / max(half_size - 1, 1)
        emb = torch.exp(-emb * torch.arange(half_size, device=x.device, dtype=x.dtype))
        emb = x.unsqueeze(-1) * emb  # (*x.shape, half_size)
        return torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)

    def __len__(self):
        return self.size


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py, originally tiny-diffusion)
class Block(nn.Module):
    """Residual block from https://github.com/tanelp/tiny-diffusion."""

    def __init__(self, size: int):
        super().__init__()
        self.ff = nn.Linear(size, size)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor):
        return x + self.act(self.ff(x))


# Source: spacetime-geometry@1cbc54f (molecular_experiments/diffusion_model_training.ipynb, ImportanceSampler)
class AdaptiveLogSNRSampler(nn.Module):
    """Piecewise-uniform log-SNR proposal adapted from spacetime-geometry's ImportanceSampler.

    Keeps the ``p`` and ``bin_edges`` float32 buffers while adding a uniform
    exploration floor, stratified draws, and order-independent bin-mean EMA updates.
    """

    def __init__(self, lambda_min=-12.0, lambda_max=12.0, bins=100, decay=0.99, exploration=0.01):
        """Convention: finite ``lambda_min < lambda_max``, ``bins >= 1``, ``0 <= decay < 1``, ``0 < exploration <= 1``."""
        super().__init__()
        self.decay = decay
        self.exploration = exploration
        self.register_buffer("p", torch.ones(bins, dtype=torch.float32))
        self.register_buffer("bin_edges", torch.linspace(lambda_min, lambda_max, bins + 1, dtype=torch.float32))

    @property
    def loss_ema(self):
        return self.p

    def bin_index(self, lam):
        return torch.searchsorted(self.bin_edges, lam, right=True).clamp(1, len(self.p)) - 1

    def probabilities(self):
        mass = self.p.clamp_min(torch.finfo(self.p.dtype).tiny)
        return (1 - self.exploration) * (mass / mass.sum()) + self.exploration / len(mass)

    def sample_stratified_uniform(self, count, generator):
        j = torch.arange(count, device=self.bin_edges.device, dtype=self.bin_edges.dtype)
        noise = torch.rand(count, device=j.device, dtype=j.dtype, generator=generator)
        return (j + noise) / count

    def uniform(self, count, generator=None):
        return torch.lerp(self.bin_edges[0], self.bin_edges[-1], self.sample_stratified_uniform(count, generator))

    def sample(self, count, generator=None):
        """Return stratified proposal draws and uniform-target importance ratios."""
        mass = self.probabilities()
        cdf = torch.cat((mass.new_zeros(1), mass.cumsum(0)))
        u = self.sample_stratified_uniform(count, generator)
        idx = torch.searchsorted(cdf, u, right=True).clamp(1, len(mass)) - 1
        fraction = ((u - cdf[idx]) / mass[idx]).clamp(0, 1)
        lam = torch.lerp(self.bin_edges[idx], self.bin_edges[idx + 1], fraction)
        return lam, 1 / (len(mass) * mass[idx])

    @torch.no_grad()
    def update(self, lam, weighted_losses):
        """Order-independent EMA update using all probe losses in each occupied bin."""
        idx = self.bin_index(lam)
        values = weighted_losses.to(self.p.dtype)
        sums = torch.zeros_like(self.p).scatter_add_(0, idx, values)
        counts = torch.zeros_like(self.p).scatter_add_(0, idx, torch.ones_like(values))
        mean = sums / counts.clamp_min(1)
        self.p.copy_(torch.where(counts > 0, self.p.lerp(mean, 1 - self.decay), self.p))

    def histogram(self):
        mass = self.probabilities()
        return {
            "bin_edges": self.bin_edges.tolist(),
            "probabilities": mass.tolist(),
            "density": (mass / self.bin_edges.diff()).tolist(),
        }


def _sample_ancestral_vp(model, dim, num_samples, num_steps, lambda_min, lambda_max, *, seed=42, wrap=True, batch_size=None):
    """Ancestral VP sampler using learned clean means and uniform log-SNR steps."""
    p = next(model.parameters())
    generator = torch.Generator(device=p.device).manual_seed(seed)
    lam = torch.linspace(lambda_min, lambda_max, num_steps + 1, device=p.device, dtype=p.dtype)
    log_alpha = 0.5 * torch.nn.functional.logsigmoid(lam)
    variance = torch.sigmoid(-lam)
    step_batch = num_samples if batch_size is None else batch_size

    outputs = []
    for start in range(0, num_samples, step_batch):
        count = min(step_batch, num_samples - start)
        x = torch.randn((count, dim), device=p.device, dtype=p.dtype, generator=generator)
        for i in range(num_steps):
            x0 = model(x, lam[i])
            mean, std = ddpm_posterior(x, x0, log_alpha[i], variance[i], log_alpha[i + 1], variance[i + 1])
            x, _, _ = gaussian_perturbation(mean, std, generator=generator)
        x = model(x, lam[-1])
        outputs.append(mod_pi(x) if wrap else x)
    return torch.cat(outputs, dim=0)


class Denoiser(nn.Module):
    """Predict the Euclidean posterior mean of canonical clean angles, E[x0 | x_t]."""

    def __init__(
        self,
        hidden_size=128,
        hidden_layers=3,
        emb_size=128,
        lambda_min=-12.0,
        lambda_max=12.0,
    ):
        """Convention: ``hidden_size >= 1``, ``hidden_layers >= 0``, and even ``emb_size >= 4``."""
        super().__init__()
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.noise_schedule = AdaptiveLogSNRSampler(lambda_min, lambda_max)
        # Match spacetime-geometry MLP(128, 3, 128): two angle SinusoidalEmbeddings + noise embedding.
        self.angle_embedding = SinusoidalEmbedding(emb_size, scale=25.0)
        self.noise_embedding = SinusoidalEmbedding(emb_size)
        self.mlp = nn.Sequential(
            nn.Linear(3 * emb_size, hidden_size),
            nn.GELU(),
            *(Block(hidden_size) for _ in range(hidden_layers)),
            nn.Linear(hidden_size, 2),
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Remap pre-refactor keys (loss_ema, _ResidualBlock.linear) to upstream names.
        old_ema = f"{prefix}noise_schedule.loss_ema"
        new_ema = f"{prefix}noise_schedule.p"
        if old_ema in state_dict and new_ema not in state_dict:
            state_dict[new_ema] = state_dict.pop(old_ema)
        mlp_prefix = f"{prefix}mlp."
        for key in list(state_dict):
            if key.startswith(mlp_prefix) and ".linear." in key:
                new_key = key.replace(".linear.", ".ff.", 1)
                if new_key not in state_dict:
                    state_dict[new_key] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x, lam):
        """Evaluate on noisy angles ``x`` of shape (N, 2) and log-SNR ``lam`` of shape (N,)."""
        lam = lam.reshape(-1).expand(len(x))  # (N,)
        angles = self.angle_embedding(x).flatten(1)  # (N, 2 * emb_size)
        noise = self.noise_embedding(lam)
        return self.mlp(torch.cat((angles, noise), dim=-1))

    @torch.no_grad()
    def sample(self, num_samples, num_steps, seed=42, wrap=True, batch_size=None):
        """Ancestral VP sampler using learned clean means and uniform log-SNR steps.

        Convention: ``num_samples >= 1`` and ``num_steps >= 1``.
        """
        return _sample_ancestral_vp(
            self,
            2,
            num_samples,
            num_steps,
            self.lambda_min,
            self.lambda_max,
            seed=seed,
            wrap=wrap,
            batch_size=batch_size,
        )


class EDMDenoiser(nn.Module):
    """EDM-preconditioned VP denoiser: D_theta(x, lam) = c_skip * x + c_out * F_theta(c_in * x, lam)."""

    def __init__(
        self,
        *,
        dim=2,
        hidden_size=128,
        hidden_layers=3,
        emb_size=128,
        coord_scale=2.0,
        sigma_data=1.0,
        lambda_min=-12.0,
        lambda_max=12.0,
    ):
        super().__init__()
        self.dim = dim
        self.sigma_data = float(sigma_data)
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.coord_embedding = SinusoidalEmbedding(emb_size, scale=coord_scale)
        self.noise_embedding = SinusoidalEmbedding(emb_size, scale=1.0)
        in_dim = dim + dim * emb_size + emb_size
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            *(Block(hidden_size) for _ in range(hidden_layers)),
            nn.Linear(hidden_size, dim),
        )

    def scalings(self, lam):
        """Return EDM input, skip, and output preconditioning factors."""
        alpha, sigma = alpha_sigma(lam)
        sd2 = self.sigma_data**2
        denom_sq = alpha.square() * sd2 + sigma.square()
        denom = denom_sq.sqrt()
        return 1.0 / denom, alpha * sd2 / denom_sq, sigma * self.sigma_data / denom

    def raw_net(self, scaled_x, lam):
        """Evaluate the unpreconditioned backbone network F_theta."""
        lam = lam.reshape(-1).expand(len(scaled_x))
        emb = self.coord_embedding(scaled_x).flatten(1)
        noise = self.noise_embedding(lam)
        return self.mlp(torch.cat((scaled_x, emb, noise), dim=-1))

    def forward(self, x, lam):
        """Evaluate D_theta(x, lam) predicting clean angles E[x0 | x_t]."""
        lam_flat = lam.reshape(-1).expand(len(x))
        c_in, c_skip, c_out = self.scalings(lam_flat)
        f_out = self.raw_net(c_in[:, None] * x, lam_flat)
        return c_skip[:, None] * x + c_out[:, None] * f_out

    @torch.no_grad()
    def sample(self, num_samples, num_steps, seed=42, wrap=True, batch_size=20480):
        """Ancestral VP sampler over batched chains."""
        return _sample_ancestral_vp(
            self,
            self.dim,
            num_samples,
            num_steps,
            self.lambda_min,
            self.lambda_max,
            seed=seed,
            wrap=wrap,
            batch_size=batch_size,
        )
