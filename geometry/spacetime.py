"""Fisher–Rao curve energies and spacetime geodesics (Karczewski et al., The Spacetime of Diffusion Models).

All functions work with a denoiser ``model(x_t, lam) -> E[x0 | x_t]`` and a schedule with ``log_snr(t)``, so they
are independent of the noise schedule. Score-based models are wrapped with ScoreDenoiser (Tweedie).
Reuses the exponential-family parameterizations and CubicSpline from rafalkarczewski/spacetime-geometry@1cbc54f.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from diffusion.schedules import VP, alpha_sigma
from geometry.spline import CubicSpline
from tqdm import tqdm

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
    """
    Return (E[x_0|x_t], E[||x_0||^2|x_t]) using a pointwise denoiser.

    If the model is score-based, E[x_0 | x_t] is obtained via Tweedie (Eq. 58):
    E[x_0 | x_t] = (x_t + sigma_t^2 * score) / alpha_t.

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
    # Keep exact signed symmetric KL terms scaled by (N - 1) / 2 (no per-term ReLU).
    segments = ((len(z) - 1) / 2) * (eta_pts.diff(dim=0) * mu_pts.diff(dim=0)).sum(dim=-1) # TODO für was sind die segments gut?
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
    desc=None,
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
    progress = tqdm(range(n_iter + 1), desc=desc, disable=desc is None, dynamic_ncols=True)
    for iteration in progress:
        encoded = curve(s)
        t = low + (high - low) * encoded[1:-1, -1:].sigmoid().clamp(eps, 1 - eps)
        # concatenate initialized points (z_a, z_b) with points of spline into one tensor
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


class ScoreDenoiser(nn.Module):
    """Wrap a score model ``model(x, t) = grad log p_t(x)`` as a denoiser (x, lam) -> E[x0 | x_t] via Tweedie:
    E[x0 | x_t] = (x_t + sigma^2 * score) / alpha, with t = schedule.t_from_log_snr(lam)."""

    def __init__(self, model, schedule):
        super().__init__()
        self.model, self.vp = model, schedule

    def forward(self, x, lam):
        alpha, sigma = alpha_sigma(lam)
        score = self.model(x, self.vp.t_from_log_snr(lam), create_graph=True)   # graph kept for the divergence
        return (x + sigma.reshape(-1, 1) ** 2 * score) / alpha.reshape(-1, 1)


def denoise_curve(model, z, vp=None):
    """Posterior mean E[x0 | x_t] at every point of a spacetime curve z = (x_t, t), shape (N, D)."""
    vp = resolve_vp_schedule(model, vp)
    x_t, t = z[:, :-1].detach().clone().requires_grad_(True), z[:, -1]
    with torch.enable_grad():
        return model(x_t, vp.log_snr(broadcast_batch_time(x_t, t))).detach()
