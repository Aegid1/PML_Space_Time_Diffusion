import torch


def get_linear_beta_function(beta_min: float, beta_max: float):
    """
    Returns:
        beta(t): Linear beta schedule as a function of time.
        log_mean_coeff(t): Logarithm of the mean coefficient in the VP SDE.
    """

    def beta(t):
        return beta_min + t * (beta_max - beta_min)

    def log_mean_coeff(t):
        return -0.5 * t * beta_min - 0.25 * t**2 * (beta_max - beta_min)

    return beta, log_mean_coeff


class VP:
    """Variance preserving SDE."""

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta, self.log_mean_coeff = get_linear_beta_function(
            beta_min=beta_min,
            beta_max=beta_max
        )

    def sde(self, x, t):
        beta_t = self.beta(t).reshape(-1)
        diffusion = torch.sqrt(beta_t)
        drift = -0.5 * beta_t.reshape(-1, *([1] * (x.ndim - 1))) * x
        return drift, diffusion

    def std(self, t):
        return torch.sqrt(self.variance(t))

    def variance(self, t):
        # Avoid cancellation near t=0, where float32 exp(log_alpha) is very close to one.
        return -torch.expm1(2 * self.log_mean_coeff(t))

    def marginal_prob(self, x, t):
        """Mean and std of the marginal at time t."""
        shape = (-1, *([1] * (x.ndim - 1)))
        mean_coeff = torch.exp(self.log_mean_coeff(t)).reshape(shape)
        return mean_coeff * x, self.std(t).reshape(shape)

    def reverse_sde(self, x, t, score):
        """Compute the reverse-time drift and diffusion from a score tensor."""
        drift, diffusion = self.sde(x, t)
        drift = -drift + diffusion.reshape(-1, *([1] * (x.ndim - 1))) ** 2 * score
        return drift, diffusion

    def noise_schedule(self, t):
        """alpha_t, sigma_t of the marginal x_t = alpha_t x_0 + sigma_t eps, shapes like t."""
        return torch.exp(self.log_mean_coeff(t)), self.std(t)