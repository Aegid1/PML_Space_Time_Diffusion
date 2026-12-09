"""Fisher-Rao curve energies and spacetime geodesics.

Reuses CubicSpline, exact divergence, and the denoising exponential family
parameterizations from rafalkarczewski/spacetime-geometry@1cbc54f.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import Optional

from scipy.integrate import quad
import torch
from torch import nn

from model.vp import VP, alpha_sigma


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py, generalized to D coords)
def exact_divergence(values, inputs, *, create_graph=False):
    """Return one exact Jacobian trace per row of a pointwise batch."""
    if not values.requires_grad:
        return inputs.new_zeros(len(inputs))
    div = inputs.new_zeros(len(inputs))
    for i in range(values.shape[1]):
        grad, = torch.autograd.grad(
            values[:, i].sum(),
            inputs,
            retain_graph=create_graph or i < values.shape[1] - 1,
            create_graph=create_graph,
            allow_unused=True,
        )
        if grad is not None:
            div = div + grad[:, i]
    return div


# Source: spacetime-geometry@1cbc54f (curves.py)
# Minimal fixes from upstream: fixed second-derivative row [0, 0, 2, 6*t],
# torch.linalg.svd(..., full_matrices=True), and t.device in eval_polynomials.
class CubicSpline(nn.Module):
    def __init__(
        self,
        begin: torch.Tensor,
        end: torch.Tensor,
        num_nodes: int = 5,
        requires_grad: bool = True,
        basis: Optional[torch.Tensor] = None,
        params: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._num_nodes = num_nodes
        # Convention: begin and end share shape (D,) or (B, D).
        _begin = begin.detach().view(1, -1) if begin.ndim == 1 else begin.detach()  # (1, D) or (B, D)
        _end = end.detach().view(1, -1) if end.ndim == 1 else end.detach()  # (1, D) or (B, D)

        self.register_buffer("begin", _begin)
        self.register_buffer("end", _end)
        if basis is None:
            basis = self.compute_basis(num_edges=num_nodes - 1).to(self.begin.device)
        self.register_buffer("basis", basis)

        if params is None:
            params = torch.zeros(
                self.begin.shape[0],
                self.basis.shape[1],
                self.begin.shape[1],
                dtype=self.begin.dtype,
                device=self.begin.device,
            )
        elif params.ndim == 2:
            params = params.unsqueeze(0)  # (1, num_basis, D)

        if requires_grad:
            self.register_parameter("params", nn.Parameter(params))
        else:
            self.register_buffer("params", params)

    def compute_basis(self, num_edges) -> torch.Tensor:
        with torch.no_grad():
            t = torch.linspace(0, 1, num_edges + 1, dtype=self.begin.dtype)[1:-1]
            end_points = torch.zeros(2, 4 * num_edges, dtype=self.begin.dtype)
            end_points[0, 0] = 1.0
            end_points[1, -4:] = 1.0

            zeroth = torch.zeros(num_edges - 1, 4 * num_edges, dtype=self.begin.dtype)
            first = torch.zeros_like(zeroth)
            second = torch.zeros_like(zeroth)
            for i, knot in enumerate(t):
                si = 4 * i
                rows = (
                    (zeroth, [1.0, knot, knot**2, knot**3]),
                    (first, [0.0, 1.0, 2.0 * knot, 3.0 * knot**2]),
                    (second, [0.0, 0.0, 2.0, 6.0 * knot]),
                )
                for mat, poly in rows:
                    fill = torch.tensor(poly, dtype=self.begin.dtype)
                    mat[i, si : si + 4] = fill
                    mat[i, si + 4 : si + 8] = -fill

            constraints = torch.cat((end_points, zeroth, first, second))
            _, S, Vh = torch.linalg.svd(constraints, full_matrices=True)
            return Vh[S.numel() :].T

    def get_coefficients(self) -> torch.Tensor:
        coeffs = self.basis.unsqueeze(0).expand(self.params.shape[0], -1, -1).bmm(self.params)  # (B, 4 * num_edges, D)
        B, num_coeffs, D = coeffs.shape
        return coeffs.view(B, num_coeffs // 4, 4, D)  # (B, num_edges, 4, D)

    def eval_polynomials(self, t: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        B, num_edges, degree, _ = coeffs.shape
        idx = torch.floor(t * num_edges).clamp(0, num_edges - 1).long()
        power = torch.arange(degree, dtype=t.dtype, device=t.device)
        tpow = t.unsqueeze(-1).pow(power)  # (B, T, degree)
        coeffs_idx = coeffs[torch.arange(B, device=t.device)[:, None], idx]
        return (tpow.unsqueeze(-1) * coeffs_idx).sum(dim=2)  # (B, T, D)

    def eval_straight_line(self, t: torch.Tensor) -> torch.Tensor:
        return torch.lerp(self.begin.unsqueeze(1), self.end.unsqueeze(1), t.unsqueeze(-1))  # (B, T, D)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        coeffs = self.get_coefficients()
        no_batch = t.ndim == 1
        if no_batch:
            t = t.expand(coeffs.shape[0], -1)
        retval = self.eval_polynomials(t, coeffs) + self.eval_straight_line(t)
        return retval.squeeze(0) if no_batch and retval.shape[0] == 1 else retval  # (T, D) or (B, T, D)


def broadcast_batch_time(x_t, t):
    """Align scalar or per-sample ``t`` with ``x_t`` of shape ``(N, D)``."""
    t = torch.as_tensor(t, dtype=x_t.dtype, device=x_t.device).reshape(-1)  # (1,) or (N,)
    return t.expand(len(x_t))


def resolve_vp_schedule(model, vp):
    if vp is not None:
        return vp
    vp = getattr(model, "vp", None)
    return VP() if vp is None else vp


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py eta(), Appendix C.2 Eq. 44)
def natural_parameter(x_t, t, vp=None):
    """Return (alpha*x_t/sigma^2, -alpha^2/(2*sigma^2)) at VP times t > 0."""
    vp = VP() if vp is None else vp
    lam = vp.log_snr(broadcast_batch_time(x_t, t))
    alpha, sigma = alpha_sigma(lam)
    eta_x = (alpha / sigma.square()).unsqueeze(1) * x_t  # (N, D)
    eta_t = -0.5 * lam.exp()
    return torch.cat((eta_x, eta_t[:, None]), dim=-1)


# Source: spacetime-geometry@1cbc54f (molecular_experiments/mol_utils.py mu(), Appendix C.2 Eq. 46)
# Minimal adaptation: uses batched exact_divergence for arbitrary dimension D and preserves
# higher-order gradients only when grad mode is enabled.
def expectation_parameter(model, x_t, t, vp=None):
    """Return (E[x_0|x_t], E[||x_0||^2|x_t]) using a pointwise denoiser.

    Convention: ``model(x_t, lam)`` returns ``(N, D)`` matching ``x_t``.
    """
    vp = resolve_vp_schedule(model, vp)
    lam = vp.log_snr(broadcast_batch_time(x_t, t))
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        x_grad = x_t if x_t.requires_grad else x_t.detach().requires_grad_(True)
        eds = model(x_grad, lam)
        div = exact_divergence(eds, x_grad, create_graph=create_graph)
        alpha, sigma = alpha_sigma(lam)
        mu_t = (sigma.square() / alpha) * div + eds.square().sum(dim=-1)
        result = torch.cat((eds, mu_t[:, None]), dim=-1)
    return result if create_graph else result.detach()


def curve_energy(model, z, vp=None, *, return_segments=False):
    """Return the energy of equally spaced ``(x_t, t)`` nodes ``z``, or per-segment terms.

    Convention: ``z`` has shape ``(N, D + 1)`` with ``N >= 2`` and ``D >= 1``.
    """
    vp = resolve_vp_schedule(model, vp)
    x_t, t = z[:, :-1], z[:, -1]
    eta_pts = natural_parameter(x_t, t, vp)
    mu_pts = expectation_parameter(model, x_t, t, vp)
    terms = eta_pts.diff(dim=0) * mu_pts.diff(dim=0)
    segments = (len(z) - 1) / 2 * terms.sum(dim=-1)
    return segments if return_segments else segments.sum()


@dataclass(frozen=True)
class GeodesicResult:
    """Best finite curve and objective values from initialization through the last evaluation."""

    points: torch.Tensor
    energies: tuple[float, ...]
    best_iteration: int
    segment_energies: torch.Tensor


@torch.enable_grad()
def compute_geodesic(
    model,
    z_a,
    z_b,
    n_points=128,
    n_iter=300,
    *,
    vp=None,
    n_controls=None,
    lr=0.1,
    time_bounds=(0.0, 1.0),
):
    """Optimize fixed-endpoint spacetime CubicSpline geodesics using Adam.

    Evaluates ``CubicSpline`` in ``(x, logit(t))`` coordinates so interior times
    stay bounded inside ``time_bounds`` via a sigmoid reparameterization.

    Convention: ``z_a`` and ``z_b`` are finite floating-point ``(D + 1,)`` tensors on the
    same device/dtype with times strictly inside ordered ``time_bounds`` in ``[0, 1]``;
    ``n_points >= 2``, ``n_iter >= 0``, ``lr > 0``, and ``2 <= n_controls <= n_points``.
    """
    n_controls = min(10, n_points) if n_controls is None else n_controls
    low, high = time_bounds

    vp = resolve_vp_schedule(model, vp)
    z_a, z_b = z_a.detach(), z_b.detach()
    eps = torch.finfo(z_a.dtype).eps

    encoded_a = torch.cat((z_a[:-1], torch.logit(((z_a[-1:] - low) / (high - low)).clamp(eps, 1 - eps))))
    encoded_b = torch.cat((z_b[:-1], torch.logit(((z_b[-1:] - low) / (high - low)).clamp(eps, 1 - eps))))
    curve = CubicSpline(begin=encoded_a, end=encoded_b, num_nodes=n_controls, requires_grad=True)
    s = torch.linspace(0, 1, n_points, dtype=z_a.dtype, device=z_a.device)

    optimizer = torch.optim.Adam(curve.parameters(), lr=lr)
    n_iter = n_iter if n_points > 2 else 0
    energies = []
    best = None
    for iteration in range(n_iter + 1):
        encoded = curve(s)
        t = low + (high - low) * encoded[1:-1, -1:].sigmoid().clamp(eps, 1 - eps)
        points = torch.cat((z_a[None], torch.cat((encoded[1:-1, :-1], t), dim=-1), z_b[None]), dim=0)
        segments = curve_energy(model, points, vp, return_segments=True)
        energy = segments.sum()
        value = float(energy.detach())
        energies.append(value)
        if not math.isfinite(value):
            break
        if best is None or value < energies[best[0]]:
            best = iteration, points.detach(), segments.detach()
        if iteration == n_iter:
            break
        gradient, = torch.autograd.grad(energy, curve.params)
        if not torch.isfinite(gradient).all():
            break
        curve.params.grad = gradient
        optimizer.step()

    if best is None:
        raise FloatingPointError("initial curve has nonfinite energy; check the model, endpoints, and time bounds")
    return GeodesicResult(best[1], tuple(energies), best[0], best[2])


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


def exact_gaussian_geodesic_curve(z_a, z_b, n_points=128, vp=None):
    """Exact Poincaré-half-space geodesic (x_t(s), t(s)) and energy for N(0,I) with equal endpoint times."""
    vp = VP() if vp is None else vp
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


def exact_gaussian_geodesic(z_a, z_b, n_points=128, vp=None):
    """Exact Poincaré-half-space geodesic t(s) and energy for N(0,I) with equal endpoint times."""
    z_exact, energy = exact_gaussian_geodesic_curve(z_a, z_b, n_points=n_points, vp=vp)
    return z_exact[:, -1], energy


def run_geometry(output):
    """Check curve energy against a 1D standard Gaussian and time one spline optimization."""
    from alanine_dipeptide.plotting import plot_gaussian_geometry

    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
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


if __name__ == "__main__":
    run_geometry(Path(__file__).resolve().parents[1] / "data" / "ms2_geometry")
