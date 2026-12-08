import torch
from mueller_brown.mueller_brown_potential import mueller_brown_potential

class AnalyticDenoiser(torch.nn.Module):
    """E[x0 | x_t] by quadrature over the Boltzmann density exp(-U/kT); differentiable in x_t."""
    def __init__(self, kT, noise_schedule_fn, grid):
        super().__init__()
        self.register_buffer("grid", grid.double())                              # (G, 2), float64
        self.register_buffer("logq", -mueller_brown_potential(self.grid) / kT)   # (G,), float64
        self.schedule = noise_schedule_fn

    def forward(self, x_t, t):
        # x_t (N, D), t (N, 1)
        alpha, sigma = self.schedule(t)
        alpha, sigma = alpha.double().reshape(-1, 1), sigma.double().reshape(-1, 1)               # (N, 1)
        d2 = ((x_t.double()[:, None, :] - alpha[:, :, None] * self.grid[None]) ** 2).sum(-1)      # (N, G)
        w = torch.softmax(self.logq[None] - d2 / (2 * sigma**2), dim=1)                           # (N, G)
        return (w @ self.grid).float()