"""Reference denoisers with known posterior mean, for validating the learned geodesics.

- AnalyticDenoiser: exact E[x0 | x_t] for a Boltzmann density exp(-U/kT) by quadrature on a grid (Müller–Brown).
  The grid spacing must be well below sigma/alpha at the smallest noise level used (e.g. n = 60 for log SNR = 4).
- StandardGaussianDenoiser: exact posterior mean for N(0, I), with an analytic curve energy for testing.
"""
from pathlib import Path
from time import perf_counter

from scipy.integrate import quad
import torch
from torch import nn

from diffusion.schedules import VP, alpha_sigma
from geometry.spacetime import compute_geodesic, curve_energy
from mueller_brown.potential import mueller_brown_potential


class AnalyticDenoiser(nn.Module):
    """E[x0 | x_t] by quadrature over exp(-U/kT) on ``grid`` (G, 2); differentiable in x_t, schedule-free (uses lam)."""

    def __init__(self, kT, grid, potential_fn=mueller_brown_potential):
        super().__init__()
        self.register_buffer("grid", torch.as_tensor(grid).double())                 # (G, 2)
        self.register_buffer("logq", -potential_fn(self.grid) / kT)                   # (G,)

    def forward(self, x_t, lam):
        alpha, sigma = (v.double().reshape(-1, 1) for v in alpha_sigma(lam))          # (N, 1)
        d2 = ((x_t.double()[:, None, :] - alpha[:, :, None] * self.grid[None]) ** 2).sum(-1)    # (N, G)
        weights = torch.softmax(self.logq[None] - d2 / (2 * sigma ** 2), dim=1)       # posterior on the grid
        return (weights @ self.grid).to(x_t.dtype)


class StandardGaussianDenoiser(nn.Module):
    """Exact posterior mean for N(0,I) under the Euclidean VP kernel."""

    def __init__(self):
        super().__init__()
        self.vp = VP()

    def forward(self, x, lam):
        alpha = alpha_sigma(lam)[0].reshape(-1, 1)  # (N, 1)
        return alpha * x


def gaussian_curve_check():
    """Compare discrete curve energies along a straight line with the analytic Gaussian Fisher metric."""
    denoiser = StandardGaussianDenoiser()
    vp = denoiser.vp
    dtype = torch.float64
    start = torch.tensor([-0.8, 0.25], dtype=dtype)
    displacement = torch.tensor([1.5, 0.3], dtype=dtype)
    t0, delta_t = 0.25, 0.5

    def exact_integrand(s):
        t = torch.tensor(t0 + delta_t * s, dtype=dtype)
        alpha = vp.log_mean_coeff(t).exp()
        var = vp.variance(t)
        # Gaussian Fisher metric in (posterior mean, isotropic variance).
        dmean = alpha * (displacement - 0.5 * vp.beta(t) * delta_t * (start + s * displacement))
        dvar = vp.beta(t) * delta_t * alpha.square()
        return (0.5 * (dmean.square().sum() / var + (dvar / var).square())).item()

    exact = quad(exact_integrand, 0, 1, epsabs=1e-12)[0]
    results = []
    for points in (8, 16, 32, 64, 128):
        s = torch.linspace(0, 1, points, dtype=dtype)
        z = torch.column_stack((start + s[:, None] * displacement, t0 + delta_t * s))
        estimated = curve_energy(denoiser, z).item()
        results.append((points, estimated, abs(estimated - exact) / exact))
    return exact, results


def run_geometry(output):
    """Check curve energy against a Gaussian and time one spline optimization; writes gaussian_geometry.txt."""
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exact, estimates = gaussian_curve_check()

    denoiser = StandardGaussianDenoiser()
    z_a = torch.tensor([-0.8, 0.25, 0.25], dtype=torch.float64)
    z_b = torch.tensor([0.7, 0.55, 0.25], dtype=torch.float64)
    # Initialize the optimizer before timing the full run.
    compute_geodesic(denoiser, z_a, z_b, n_points=128, n_controls=10, n_iter=1, lr=0.1)
    start = perf_counter()
    curve = compute_geodesic(denoiser, z_a, z_b, n_points=128, n_controls=10, n_iter=150, lr=0.1)
    elapsed = perf_counter() - start

    with (output / "gaussian_geometry.txt").open("w") as file:
        print(f"Exact Gaussian energy: {exact:.12g}", file=file)
        print("Points, estimate, relative error", file=file)
        for points, estimate, error in estimates:
            print(f"{points}, {estimate:.12g}, {error:.12g}", file=file)
        print(f"Spline energy (initial, best): {curve.energies[0]:.12g}, {curve.energies[curve.best_iteration]:.12g}", file=file)
        print(f"Milliseconds per update: {elapsed * 1000 / (len(curve.energies) - 1):.3f}", file=file)
    print(f"Gaussian energy at 128 points: relative error {estimates[-1][2]:.3g}.", flush=True)
