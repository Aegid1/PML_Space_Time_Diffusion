"""Transition paths along spacetime geodesics (Algorithm 1), MEP via the string method and path helpers.

Paths and helpers work in the plane or, with ``periodic=True``, on the torus [-pi, pi)^2 (dihedral angles).
"""
import numpy as np
import torch
from tqdm import tqdm

from diffusion.schedules import alpha_sigma


@torch.no_grad()
def transition_path(geodesic, potential_fn, vp, n_paths, steps_per_point, dt, kT=1.0):
    """
    Annealed Langevin dynamics along a spacetime geodesic. At every geodesic point (x_t, t) the chains take K steps
    on the denoising Boltzmann distribution p(x0 | x_t) ∝ exp(-U(x0)/kT - SNR/2 ||x0 - x_t/alpha||^2) (Eq. 19);
    each point starts from the samples of the previous one.

    geodesic     : torch.Tensor (N, D + 1), points (x_t, t)
    potential_fn : torch (n, D) -> (n,), energy U (e.g. Müller–Brown, or the alanine surrogate with kT = 1)
    vp           : schedule of the geodesic's time axis (log_snr(t))

    Returns np.ndarray (n_paths, N * K + 1, D), all states of the chains, starting at x_a.
    """
    x = geodesic[0, :-1].repeat(n_paths, 1)                                   # (n_paths, D)
    paths = [x.numpy().copy()]                                                # list of (n_paths, D) items
    for point in tqdm(geodesic, desc="Transition paths"):                     # outer loop: geodesic points
        lam = vp.log_snr(point[-1:])
        alpha, snr = alpha_sigma(lam)[0].reshape(()), lam.exp().reshape(())
        anchor = point[:-1] / alpha                                           # x_t / alpha
        for _ in range(steps_per_point):
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                energy = potential_fn(x) / kT + 0.5 * snr * ((x - anchor) ** 2).sum(dim=1)
                grad, = torch.autograd.grad(energy.sum(), x)
            x = x.detach() - grad * dt + (2 * dt) ** 0.5 * torch.randn_like(x)
            paths.append(x.numpy().copy())
    return np.stack(paths, axis=1)


def wrap_angles(points):
    """Map angles to [-pi, pi)."""
    return (np.asarray(points, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def displacement(a, b, periodic=False):
    """b - a, shortest image on the torus if periodic."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    return wrap_angles(d) if periodic else d

# TODO das nochmal anschauen
def reactive_segment(path, a, b, radius=0.2, periodic=False):
    """Part of a path from its last exit of basin A to its first entry into basin B (basin: distance < radius);
    None if the path never reaches B."""
    in_b = np.where(np.linalg.norm(displacement(b, path, periodic), axis=1) < radius)[0]
    if len(in_b) == 0:
        return None
    in_a = np.where(np.linalg.norm(displacement(a, path[:in_b[0]], periodic), axis=1) < radius)[0]
    return path[(in_a[-1] if len(in_a) else 0):in_b[0] + 1]

# TODO das nochmal anschauen
def resample_path(xy, n):
    """n points equally spaced in arc length (xy continuous, i.e. unwrapped)."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, xy[:, k]) for k in range(xy.shape[1])])

# TODO das nochmal anschauen
def string_method_mep(energy_fn, grad_fn, a, b, periodic=False, n_images=64, n_iter=4000, max_step=5e-3, via=None):
    """
    Minimum energy path with the simplified string method (E, Ren, Vanden-Eijnden 2007), for systems without known
    saddle points (Müller–Brown: mueller_brown.analysis.minimum_energy_path). Endpoints stay fixed; `via` picks the
    transition channel of the initial string. energy_fn / grad_fn: NumPy (M, D) -> (M,) / (M, D).
    Returns the (unwrapped) path (n_images, D) and the index of its highest image (saddle estimate).
    """
    anchors = [a, *(via or []), b]
    steps = [displacement(p, q, periodic) for p, q in zip(anchors[:-1], anchors[1:])]
    string = resample_path(np.asarray(a, float) + np.cumsum([np.zeros_like(steps[0]), *steps], axis=0), n_images)
    for _ in range(n_iter):
        grad = grad_fn(string[1:-1])
        inner = string[1:-1] - grad * (max_step / max(np.abs(grad).max(), 1e-12))    # bounded step
        string = resample_path(np.vstack([string[:1], inner, string[-1:]]), n_images)
    return string, int(np.argmax(energy_fn(string)))
