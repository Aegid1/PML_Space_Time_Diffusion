"""Energy-based score model of Milestone 1 (Müller–Brown, linear-beta VP schedule)."""
import torch
from torch import nn
from tqdm import tqdm
from diffusion.schedules import VP


class EnergyScoreModel(nn.Module):
    """Energy-based MLP E_theta(x, t); the score is -grad_x E_theta(x, t)."""

    def __init__(self, dim=2, hidden_dim=92, n_layers=3):
        super().__init__()
        self.dim = dim
        self.vp = VP()
        layers, in_dim = [], dim + 1                     # data dims + noise level
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def energy(self, x: torch.Tensor, t: torch.Tensor):
        """E_theta(x, t), shape (N,)."""
        return self.mlp(torch.cat([x, t.reshape(-1, 1)], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, create_graph: bool = True):
        """Score s_theta(x, t) = -grad_x E_theta(x, t), shape (N, dim). create_graph is needed for training."""
        x.requires_grad_(True)
        return -torch.autograd.grad(self.energy(x, t).sum(), x, create_graph=create_graph)[0]

    @torch.no_grad()
    def sample(self, num_samples, num_steps, seed=42, eps=0.0):
        """Integrate the reverse VP SDE over num_steps intervals ending at eps."""
        torch.manual_seed(seed)
        self.eval()
        parameter = next(self.parameters())
        ts = torch.linspace(1, eps, num_steps + 1, device=parameter.device, dtype=parameter.dtype)
        x = torch.randn(num_samples, self.dim, device=parameter.device, dtype=parameter.dtype)
        for i in tqdm(range(num_steps), desc="Sampling"):
            t, dt = ts[i].expand(num_samples), ts[i] - ts[i + 1]
            with torch.enable_grad():                    # the score is a gradient of the energy
                score = self.forward(x, t, create_graph=False)
            drift, diffusion = self.vp.reverse_sde(x, t, score)
            x = x + drift * dt + diffusion * torch.sqrt(dt) * torch.randn_like(x)
        return x


def load_energy_model(path, device="cpu"):
    """EnergyScoreModel with the Milestone-1 architecture and the weights from ``path``."""
    model = EnergyScoreModel(dim=2, hidden_dim=92, n_layers=3)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
