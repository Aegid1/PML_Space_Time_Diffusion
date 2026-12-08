"""Gaussian perturbation, score-matching residual, Euler–Maruyama and DDPM posterior helpers.

Shape convention: states, drifts, scores and noise use (N, D); per-sample time coefficients use (N, 1) or scalars.
Ported from noegroup/ScoreMD@149b1ec (third_party/licenses/ScoreMD.txt).
"""
import torch


# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/utils.py)
def gaussian_perturbation(mean, std, *, noise=None, generator=None):
    """Draw from a Gaussian marginal or evaluate it with fixed standard noise."""
    if noise is None:
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    return mean + std * noise, noise, std


def perturb(t, sde, data, *, noise=None, generator=None):
    """Perturb clean data with the marginal of ``sde``; returns (x_t, noise, std)."""
    mean, std = sde.marginal_prob(data, t)
    return gaussian_perturbation(mean, std, noise=noise, generator=generator)


def errors(noise, score, std, likelihood_weighting=False):
    """Denoising score-matching residual."""
    return noise / std + score if likelihood_weighting else noise + std * score


# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/solvers.py)
def euler_maruyama_step(x, drift, diffusion, dt, *, generator=None):
    """Single Euler–Maruyama update returning (x_next, x_mean)."""
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    x_mean = x + drift * dt
    return x_mean + diffusion * dt**0.5 * noise, x_mean


def ddpm_posterior(x, clean, log_alpha, variance, previous_log_alpha, previous_variance):
    """Mean and standard deviation of an ancestral VP posterior."""
    log_ratio = log_alpha - previous_log_alpha
    step_variance = -torch.expm1(2 * log_ratio)
    clean_coeff = previous_log_alpha.exp() * step_variance / variance
    noisy_coeff = log_ratio.exp() * previous_variance / variance
    posterior_variance = previous_variance * step_variance / variance
    return clean_coeff * clean + noisy_coeff * x, posterior_variance.sqrt()
