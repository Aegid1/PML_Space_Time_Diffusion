"""Variance-preserving noise schedules.

Every schedule maps a diffusion time t in [0, 1] to log SNR lam = log(alpha^2 / sigma^2). For a VP process lam fixes
alpha and sigma (alpha^2 = sigmoid(lam), sigma^2 = sigmoid(-lam)), so all code that only needs the noise level works
with any schedule through ``log_snr`` / ``t_from_log_snr``.

- VP              linear beta (Milestone 1, Müller–Brown), ported from noegroup/ScoreMD@149b1ec
- VPLogSNRLinear  log SNR linear in t (Karczewski et al., App. G.1), used for alanine dipeptide
"""
import torch
import torch.nn.functional as F


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py)
def alpha_sigma(lam):
    """alpha, sigma of the VP process parameterized by lam = log SNR."""
    return torch.sigmoid(lam).sqrt(), torch.sigmoid(-lam).sqrt()


# Source: ScoreMD@149b1ec (src/scoremd/diffusion/classic/sde.py & utils.py)
class VP:
    """Variance preserving SDE with linear beta(t) = beta_min + t (beta_max - beta_min)."""

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t):
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def log_mean_coeff(self, t):
        return -0.5 * t * self.beta_min - 0.25 * t**2 * (self.beta_max - self.beta_min)

    def sde(self, x, t):
        beta_t = self.beta(t).reshape(-1, 1)  # (N, 1)
        return -0.5 * beta_t * x, torch.sqrt(beta_t)

    def std(self, t):
        return torch.sqrt(self.variance(t))

    def variance(self, t):
        return -torch.expm1(2 * self.log_mean_coeff(t))    # expm1 avoids cancellation near t = 0 in float32

    def log_snr(self, t):
        return 2 * self.log_mean_coeff(t) - torch.log(self.variance(t))

    def t_from_log_snr(self, lam):
        """Inverse of log_snr: solves -log alpha_t = 0.5 * softplus(-lam), a quadratic equation in t."""
        lam = torch.as_tensor(lam)
        c = 0.5 * F.softplus(-lam)
        a, b = 0.25 * (self.beta_max - self.beta_min), 0.5 * self.beta_min
        return (-b + torch.sqrt(b**2 + 4 * a * c)) / (2 * a)

    def marginal_prob(self, x, t):
        """Mean (N, D) and std (N, 1) of the marginal at time t."""
        return torch.exp(self.log_mean_coeff(t)).reshape(-1, 1) * x, self.std(t).reshape(-1, 1)

    def reverse_sde(self, x, t, score):
        """Reverse-time drift (N, D) and diffusion (N, 1)."""
        drift, diffusion = self.sde(x, t)
        return -drift + diffusion.square() * score, diffusion

    def noise_schedule(self, t):
        """alpha_t, sigma_t of x_t = alpha_t x_0 + sigma_t eps, shapes like t."""
        return torch.exp(self.log_mean_coeff(t)), self.std(t)


class VPLogSNRLinear:
    """VP schedule with log SNR linear in t: lam(t) = lam_max + (lam_min - lam_max) t (Karczewski et al., App. G.1)."""

    def __init__(self, lam_max=10.0, lam_min=-10.0):
        self.lam_max, self.lam_min = lam_max, lam_min

    def log_snr(self, t):
        return self.lam_max + (self.lam_min - self.lam_max) * t

    def t_from_log_snr(self, lam):
        return (self.lam_max - torch.as_tensor(lam)) / (self.lam_max - self.lam_min)

    def noise_schedule(self, t):
        return alpha_sigma(self.log_snr(t))
