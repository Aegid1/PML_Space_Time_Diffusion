import torch
import torch.nn.functional as F

class VPLogSNRLinear:
    """VP schedule with log-SNR linear in t (Karczewski et al., App. G.1)."""
    def __init__(self, lam_max=10.0, lam_min=-10.0):
        self.lam_max, self.lam_min = lam_max, lam_min

    def log_snr(self, t):
        return self.lam_max + (self.lam_min - self.lam_max) * t

    def noise_schedule(self, t):
        lam = self.log_snr(t)
        return torch.sigmoid(lam).sqrt(), torch.sigmoid(-lam).sqrt()

    def t_from_log_snr(self, lam):
        return (self.lam_max - lam) / (self.lam_max - self.lam_min)


def beta_t_from_log_snr(lam, beta_min=0.1, beta_max=20.0):
    """t of the linear-beta VP schedule with the same log SNR: solves -log alpha_t = 0.5 * softplus(-lam)."""
    c = 0.5 * F.softplus(-lam)
    a, b = 0.25 * (beta_max - beta_min), 0.5 * beta_min
    return (-b + torch.sqrt(b**2 + 4 * a * c)) / (2 * a)