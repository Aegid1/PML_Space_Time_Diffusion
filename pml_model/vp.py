"""Variance-preserving schedules, SDE helpers, and Gaussian transitions.

Shape convention: states, drifts, scores, and noise use ``(N, D)``; per-sample
time coefficients (``beta_t``, ``mean_coeff``, ``std``, ``diffusion``) use
``(N, 1)`` or a scalar so broadcasting works without rank-matching helpers.

Includes VP SDE, perturbation, Euler-Maruyama, and DDPM posterior helpers ported
from noegroup/ScoreMD@149b1ec (third_party/licenses/ScoreMD.txt), and
alpha_sigma from rafalkarczewski/spacetime-geometry@1cbc54f.
"""

import torch

# def get_linear_beta_function(beta_min: float, beta_max: float):
#     """
#     Returns:
#         beta(t): Linear beta schedule as a function of time.
#         log_mean_coeff(t): Logarithm of the mean coefficient in the VP SDE.
#     """
#
#     def beta(t):
#         return beta_min + t * (beta_max - beta_min)
#
#     def log_mean_coeff(t):
#         return -0.5 * t * beta_min - 0.25 * t**2 * (beta_max - beta_min)
#
#     return beta, log_mean_coeff

# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/sde.py & utils.py)
class VP:
    """Variance preserving (VP) SDE ported from ScoreMD."""

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t):
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def log_mean_coeff(self, t):
        return -0.5 * t * self.beta_min - 0.25 * t**2 * (self.beta_max - self.beta_min)

    def sde(self, x, t):
        beta_t = self.beta(t).reshape(-1, 1)  # (N, 1)
        diffusion = torch.sqrt(beta_t)
        drift = -0.5 * beta_t * x
        return drift, diffusion

    def std(self, t):
        return torch.sqrt(self.variance(t))

    def variance(self, t):
        # Use expm1 to avoid cancellation near t=0 in float32.
        return -torch.expm1(2 * self.log_mean_coeff(t))

    def log_snr(self, t):
        return 2 * self.log_mean_coeff(t) - torch.log(self.variance(t))

    # def marginal_prob(self, x, t):
    #     """Mean and std of the marginal at time t."""
    #     shape = (-1, *([1] * (x.ndim - 1)))
    #     mean_coeff = torch.exp(self.log_mean_coeff(t)).reshape(shape)
    #     return mean_coeff * x, self.std(t).reshape(shape)

    def marginal_prob(self, x, t):
        """Mean ``(N, D)`` and std ``(N, 1)`` of the marginal at time t."""
        mean_coeff = torch.exp(self.log_mean_coeff(t)).reshape(-1, 1)  # (N, 1)
        std = self.std(t).reshape(-1, 1)  # (N, 1)
        return mean_coeff * x, std

    # def reverse_sde(self, x, t, score):
    #     """Compute the reverse-time drift and diffusion from a score tensor."""
    #     drift, diffusion = self.sde(x, t)
    #     drift = -drift + diffusion.reshape(-1, *([1] * (x.ndim - 1))) ** 2 * score
    #     return drift, diffusion

    def reverse_sde(self, x, t, score):
        """Compute the reverse-time drift ``(N, D)`` and diffusion ``(N, 1)``."""
        drift, diffusion = self.sde(x, t)
        drift = -drift + diffusion.square() * score
        return drift, diffusion

    def noise_schedule(self, t):
        """alpha_t, sigma_t of the marginal x_t = alpha_t x_0 + sigma_t eps, shapes like t."""
        return torch.exp(self.log_mean_coeff(t)), self.std(t)


# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/utils.py)
def gaussian_perturbation(mean, std, *, noise=None, generator=None):
    """Draw from a Gaussian marginal or evaluate it with fixed standard noise."""
    if noise is None:
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    return mean + std * noise, noise, std


def perturb(t, sde, data, *, noise=None, generator=None):
    """Perturb clean data using ``sde.marginal_prob``."""
    mean, std = sde.marginal_prob(data, t)
    return gaussian_perturbation(mean, std, noise=noise, generator=generator)


def errors(noise, score, std, likelihood_weighting=False):
    """Score-matching residual from ScoreMD's ``classic/utils.py``."""
    return noise / std + score if likelihood_weighting else noise + std * score


# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/solvers.py)
def euler_maruyama_step(x, drift, diffusion, dt, *, generator=None):
    """Single Euler-Maruyama update returning ``(x_next, x_mean)``."""
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    x_mean = x + drift * dt
    x_next = x_mean + diffusion * dt**0.5 * noise
    return x_next, x_mean


def ddpm_posterior(x, clean, log_alpha, variance, previous_log_alpha, previous_variance):
    """Mean and standard deviation of an ancestral VP posterior."""
    log_ratio = log_alpha - previous_log_alpha
    step_variance = -torch.expm1(2 * log_ratio)
    clean_coeff = previous_log_alpha.exp() * step_variance / variance
    noisy_coeff = log_ratio.exp() * previous_variance / variance
    posterior_variance = previous_variance * step_variance / variance
    return clean_coeff * clean + noisy_coeff * x, posterior_variance.sqrt()


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py)
def alpha_sigma(l):
    """Calculate the SDE parameters for the VP-SDE parameterized with l=logSNR(t)."""
    alpha = torch.sigmoid(l).sqrt()
    sigma = torch.sigmoid(-l).sqrt()
    return alpha, sigma
