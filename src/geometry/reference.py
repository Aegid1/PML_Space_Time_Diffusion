"""Reference denoisers with known posterior mean, for validating the learned geodesics.

- AnalyticDenoiser: exact E[x0 | x_t] for a Boltzmann density exp(-U/kT) by quadrature on a grid (Müller–Brown).
  The grid spacing must be well below sigma/alpha at the smallest noise level used (e.g. n = 60 for log SNR = 4).
- StandardGaussianDenoiser: exact posterior mean for N(0, I), with an analytic curve energy for testing.
"""
import math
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
        self.register_buffer("grid_sq", self.grid.square().sum(dim=-1))               # (G,)
        self.register_buffer("logq", -potential_fn(self.grid) / kT)                   # (G,)

    def posterior_weights(self, x_t, lam):
        alpha, sigma = (v.double().reshape(-1, 1) for v in alpha_sigma(lam))          # (N, 1)
        x = x_t.double()
        d2 = x.square().sum(dim=-1, keepdim=True) - 2.0 * alpha * (x @ self.grid.T) + alpha.square() * self.grid_sq[None]
        return torch.softmax(self.logq[None] - d2 / (2.0 * sigma.square()), dim=1)    # (N, G)

    def forward(self, x_t, lam):
        return (self.posterior_weights(x_t, lam) @ self.grid).to(x_t.dtype)

    def expectation(self, x_t, lam):
        """Exact (E[x0 | x_t], E[||x0||^2 | x_t]) without autograd divergence."""
        weights = self.posterior_weights(x_t, lam)
        mean = weights @ self.grid
        second_moment = (weights @ self.grid_sq)[:, None]
        return torch.cat((mean, second_moment), dim=-1).to(x_t.dtype)


class StandardGaussianDenoiser(nn.Module):
    """Exact posterior mean for N(0,I) under the Euclidean VP kernel."""

    def __init__(self):
        super().__init__()
        self.vp = VP()

    def forward(self, x, lam):
        alpha = alpha_sigma(lam)[0].reshape(-1, 1)  # (N, 1)
        return alpha * x


def gaussian_curve_check():
    """Compare discrete curve energies along a 1D straight chord with the analytic Gaussian Fisher metric."""
    denoiser = StandardGaussianDenoiser()
    vp = denoiser.vp
    dtype = torch.float64
    start = torch.tensor([-1.0], dtype=dtype)
    displacement = torch.tensor([2.0], dtype=dtype)
    t0, delta_t = 0.25, 0.5
    dim = len(start)

    def exact_integrand(s):
        t = torch.tensor(t0 + delta_t * s, dtype=dtype)
        alpha = vp.log_mean_coeff(t).exp()
        var = vp.variance(t)
        # Gaussian Fisher metric in (posterior mean, isotropic variance).
        dmean = alpha * (displacement - 0.5 * vp.beta(t) * delta_t * (start + s * displacement))
        dvar = vp.beta(t) * delta_t * alpha.square()
        return (0.5 * (dmean.square().sum() / var + 0.5 * dim * (dvar / var).square())).item()

    exact = quad(exact_integrand, 0, 1, epsabs=1e-12)[0]
    results = []
    for points in (8, 16, 32, 64, 128):
        s = torch.linspace(0, 1, points, dtype=dtype)
        z = torch.column_stack((start + s[:, None] * displacement, t0 + delta_t * s))
        estimated = curve_energy(denoiser, z).item()
        results.append((points, estimated, abs(estimated - exact) / exact))
    return exact, results


def exact_gaussian_geodesic_curve(z_a, z_b, n_points=128):
    """Exact hyperbolic geodesic (x_t(s), t(s)) and energy for N(0, I) with equal endpoint times."""
    vp = VP()
    t0 = z_a[-1]
    alpha_0 = vp.log_mean_coeff(t0).exp()
    sigma_0 = vp.variance(t0).sqrt()
    x_a, x_b = z_a[:-1], z_b[:-1]
    dim = len(x_a)
    u_a = alpha_0 * x_a / math.sqrt(2 * dim)
    u_b = alpha_0 * x_b / math.sqrt(2 * dim)
    du = u_b - u_a
    du_sq = du.square().sum()
    d_h = torch.acosh(1.0 + du_sq / (2.0 * sigma_0.square()))
    radius = torch.sqrt(sigma_0.square() + du_sq / 4.0)
    s = torch.linspace(0, 1, n_points, dtype=z_a.dtype, device=z_a.device)
    theta = (s - 0.5) * d_h
    sigma_s = radius / torch.cosh(theta)
    alpha_s = torch.sqrt(1.0 - sigma_s.square())
    u_mid = 0.5 * (u_a + u_b)
    if float(du_sq) > 0.0:
        u_dir = du / du.norm()
        u_s = u_mid[None, :] + (radius * torch.tanh(theta))[:, None] * u_dir[None, :]
    else:
        u_s = u_mid[None, :].expand(n_points, dim)
    x_exact = math.sqrt(2 * dim) * u_s / alpha_s[:, None]
    integral_beta = -torch.log1p(-sigma_s.square())
    delta_beta = vp.beta_max - vp.beta_min
    t_exact = (-vp.beta_min + torch.sqrt(vp.beta_min**2 + 2.0 * delta_beta * integral_beta)) / delta_beta
    return torch.cat((x_exact, t_exact[:, None]), dim=-1), float(dim * d_h.square())


def run_geometry(output):
    """Check curve energy against a 1D standard Gaussian and time one spline optimization."""
    from plotting.geometry import plot_gaussian_geometry

    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exact, estimates = gaussian_curve_check()

    denoiser = StandardGaussianDenoiser()
    z_a = torch.tensor([-1.0, 0.25], dtype=torch.float64)
    z_b = torch.tensor([1.0, 0.25], dtype=torch.float64)
    # Initialize the optimizer before timing the full run.
    compute_geodesic(denoiser, z_a, z_b, n_points=128, n_controls=10, n_iter=1, lr=0.15)
    start = perf_counter()
    curve = compute_geodesic(denoiser, z_a, z_b, n_points=128, n_controls=10, n_iter=800, lr=0.15)
    elapsed = perf_counter() - start
    exact_curve, exact_geodesic_energy = exact_gaussian_geodesic_curve(z_a, z_b, n_points=128)
    plot_gaussian_geometry(estimates, curve, exact_curve, exact_geodesic_energy, output / "gaussian_geometry.pdf")

    with (output / "gaussian_geometry.txt").open("w") as file:
        print(f"Exact Gaussian energy: {exact:.12g}", file=file)
        print("Points, estimate, relative error", file=file)
        for points, estimate, error in estimates:
            print(f"{points}, {estimate:.12g}, {error:.12g}", file=file)
        print(f"Spline energy (initial, best): {curve.energies[0]:.12g}, {curve.energies[curve.best_iteration]:.12g}", file=file)
        print(f"Exact hyperbolic geodesic energy: {exact_geodesic_energy:.12g}", file=file)
        print(f"Peak time (spline, exact): {curve.points[:, -1].max().item():.12g}, {exact_curve[:, -1].max().item():.12g}", file=file)
        print(f"Milliseconds per update: {elapsed * 1000 / (len(curve.energies) - 1):.3f}", file=file)
    print(f"Gaussian energy at 128 points: relative error {estimates[-1][2]:.3g}.", flush=True)
