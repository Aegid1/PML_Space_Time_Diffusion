### Implementation based on https://github.com/rafalkarczewski/spacetime-geometry/blob/main/molecular_experiments/mol_utils.py
import numpy as np
import torch
import tqdm
from curves import CubicSpline

def natural_parameter(x_t, t, noise_schedule_fn):
    """
    Natural parameter of the denoising distribution p(x_0 | x_t) (Eq. 15 in the paper).
    Depends on the spacetime point and the noise schedule. The schedule must be the one the model was trained with.

        eta(x_t, t) = ( alpha_t / sigma_t^2 * x_t ,  -alpha_t^2 / (2 sigma_t^2) )

    Parameters
    ----------
    x_t : torch.Tensor, `space` component of shape (N, D)
    t : torch.Tensor, `time` component of shape (N,)
    noise_schedule_fn : callable, maps the time component of shape (N,) to a tuple (alpha, sigma)

    Returns
    ----------
    eta_t : torch.Tensor, `time` component of the natural parameter with shape (N,)
    eta_x : torch.Tensor, `space` component of the natural parameter with shape (N, D)
    """
    alpha, sigma = noise_schedule_fn(t)           # (N,), (N,)

    eta_t = (-0.5 * alpha**2 / sigma**2).squeeze() # (N,)
    # eta_x = (alpha / sigma**2).unsqueeze(1) * x_t # (N, D)
    eta_x = (alpha / sigma**2) * x_t # (N, D)
    return eta_t, eta_x


def expectation_parameter(model, x_t, t, noise_schedule_fn, model_is_score_based=False):
    """
    Expectation parameter mu(x_t, t) (eq. 15) for which the dimension D of x_t is assumed to be D=2.

    mu_x = E[x_0 | x_t]          ≈ x0_hat(x_t)
    mu_t = E[||x_0||^2 | x_t]    ≈ ||x0_hat||^2 + (sigma_t^2 / alpha_t) * div_x x0_hat(x_t)

    If the model is score-based, E[x_0 | x_t] is obtained via Tweedie (Eq. 58):
    E[x_0 | x_t] = (x_t + sigma_t^2 * score) / alpha_t.

    Parameters
    ----------
    model : callable, returns x0_hat (or the score) for inputs (x_t, t)
    x_t : torch.Tensor, shape (N, D), noisy points
    t : torch.Tensor, shape (N,), diffusion times
    noise_schedule_fn : callable, t -> (alpha_t, sigma_t)
    model_is_score_based : bool, model returns score instead of x0_hat

    Returns
    -------
    mu_t : torch.Tensor, shape (N,), 'time' component
    mu_x : torch.Tensor, shape (N, D), 'space' component
    """

    x_t.requires_grad_(True)
    alpha, sigma = noise_schedule_fn(t)

    N = x_t.shape[0]
    if alpha.shape == (N, 1):  # alpha and sigma as (N,) for the following calculations
        alpha = alpha.squeeze(-1)
    if sigma.shape == (N, 1):
        sigma = sigma.squeeze(-1)
    if alpha.shape != (N,) or sigma.shape != (N,):
        raise ValueError(
            f"alpha/sigma must have shape ({N},) or ({N}, 1), got {tuple(alpha.shape)} and {tuple(sigma.shape)}")

    if model_is_score_based:
        score = model(x_t, t, create_graph=True)  # (N, D); gradient needed for the divergence
        eds = (x_t + sigma[:, None] ** 2 * score) / alpha[:, None]  # (N, D); assumes the model returns -∇ log p_t(x_t)
    else:
        eds = model(x_t, t)  # (N, D)

    div = 0
    div += torch.autograd.grad(eds[:, 0].sum(), x_t, create_graph=True)[0][:, 0]
    div += torch.autograd.grad(eds[:, 1].sum(), x_t, create_graph=True)[0][:, 1]  # (N,); trace of the Jacobian

    mu_t = (eds ** 2).sum(dim=1) + (sigma ** 2 / alpha) * div  # (N,)
    mu_x = eds  # (N, D)
    return mu_t, mu_x


def curve_energy(model, noise_schedule_fn, z, model_is_score_based=False):
    """
    Simulation-free energy of a discretized spacetime curve, Eq. (14):
    E ≈ (N-1)/2 * sum_n (eta_{n+1} - eta_n)^T (mu_{n+1} - mu_n).

    Parameters
    ----------
    model : denoiser (or score model) with attribute noise_schedule_fn
    z : torch.Tensor, shape (N, D+1), curve points z_n = (x_{t_n}, t_n), time in last column
    model_is_score_based : bool, describing the type of the model

    Returns
    -------
    energy : torch.Tensor, scalar
    """
    x_t, t = z[:, :2], z[:, 2:] # t is between (0,1)
    N = x_t.shape[0]
    eta_t, eta_x = natural_parameter(x_t, t, noise_schedule_fn)  # (N,), (N,D)
    mu_t, mu_x = expectation_parameter(model, x_t, t, noise_schedule_fn, model_is_score_based) # (N,), (N,D)

    x_prod = ((eta_x[1:] - eta_x[:-1]) * (mu_x[1:] - mu_x[:-1])).sum(dim=1)
    t_prod = (eta_t[1:] - eta_t[:-1]) * (mu_t[1:] - mu_t[:-1])
    return (N-1)/2 * (t_prod + x_prod).sum() # constant factor could be ignored from an optimization perspective


def compute_geodesic(model, noise_schedule_fn, z_a, z_b, n_points=128, n_iter=5_000, num_nodes=10, model_is_score_based:bool=False):
    """
    Spacetime geodesic between z_a and z_b (Algorithm 3). The curve is a cubic spline with fixed endpoints
    (initialized as the straight line), optimized with Adam on the energy of Eq. (14).
    The spline lives in (x, logit t), so t = sigmoid(.) stays in (0, 1) along the whole curve.

    Parameters
    ----------
    model : denoiser with attribute noise_schedule_fn
    z_a, z_b : torch.Tensor, shape (D+1,), endpoints (x, t_min)
    n_points : int, discretization points N of the curve
    n_iter : int, optimization steps
    num_nodes : int, spline nodes incl. endpoints (more nodes = more flexible curve)
    model_is_score_based : bool, passed to curve_energy

    Returns
    -------
    z : np.ndarray, shape (n_points, D+1), optimized curve
    energies : list of float, energy per iteration
    """
    model.eval()
    model.requires_grad_(False)

    to_latent = lambda z: torch.cat([z[:2], torch.logit(z[2:])]) # sigmoid(0.001) ≈ 0.5 -> torch.logit(0.001) ≈ -4.5
    curve = CubicSpline(begin=to_latent(z_a), end=to_latent(z_b), num_nodes=num_nodes)
    optimizer = torch.optim.Adam(curve.parameters(), lr=1e-1)
    t_tensor = torch.linspace(0, 1, n_points).unsqueeze(0)
    energies = []
    pbar = tqdm.tqdm(range(n_iter))
    for _ in pbar:
        optimizer.zero_grad()
        z = curve(t_tensor)[0]
        t = torch.sigmoid(z[:, 2:])
        z = torch.cat((z[:, :2], t), dim=1) # torch.sigmoid() to make sure t stays in (0,1) TODO muss hier nicht torch.logit verwendet werden?
        loss = curve_energy(model, noise_schedule_fn,  z, model_is_score_based)
        loss.backward()
        optimizer.step()
        energies.append(loss.item())
        pbar.set_postfix({"energy": loss.item()})

    with torch.no_grad():
        z = curve(t_tensor)[0]
        t = torch.sigmoid(z[:, 2:])
        z = torch.cat((z[:, :2], t), dim=1)

    return z.detach(), energies


def transition_path(geodesic, potential_fn, noise_schedule_fn, n_paths, steps_per_point, dt, kT=1.0):
    """
    Transition paths via annealed Langevin dynamics along a spacetime geodesic (Algorithm 1).
    At each geodesic point gamma_n = (x_t, t), K Langevin steps sample the denoising distribution

    Parameters
    ----------
    geodesic : torch.Tensor, shape (N, D+1), points (x_t, t) with t in (0, 1)
    potential_fn : callable, torch.Tensor (n, D) -> (n,), energy U(x) (e.g. Müller–Brown)
    noise_schedule_fn : callable, t -> (alpha_t, sigma_t)
    n_paths : int, number of independent paths
    steps_per_point : int, Langevin steps K per geodesic point
    dt : float, Langevin step size
    kT : float, temperature of the Boltzmann distribution q ∝ exp(-U / kT)

    Returns
    -------
    paths : np.ndarray, shape (n_paths, N * K + 1, D), all states of the chains, starting at x_a
    """
    # copy the start point for the number of desired paths
    x = geodesic[0, :2].repeat(n_paths, 1)                                  # (n_paths, D), all paths start at x_a
    paths = [x.numpy().copy()]                                              # list of (n_paths, D) items

    for z in tqdm.tqdm(geodesic):                                           # outer loop: geodesic points
        x_t, t = z[:2], z[2:]                                               # space=(D,), time=(1,)
        alpha, sigma = noise_schedule_fn(t)
        alpha, sigma = alpha.reshape(()), sigma.reshape(())                 # alpha, sigma shape = () -> scalar
        snr = alpha**2 / sigma**2

        for _ in range(steps_per_point):                                    # inner loop: K Langevin steps
            x = x.detach().requires_grad_(True)

            squared_norm = ((x -  (x_t / alpha)[None, :]) ** 2).sum(dim=1)  # shape=(n_paths, D)
            energy = potential_fn(x) / kT + 0.5 * snr * squared_norm        # shape=(n_paths, )
            grad = torch.autograd.grad(energy.sum(), x)[0]                  # shape=(n_paths, D)

            x = x.detach() - grad * dt + (2 * dt)**0.5 * torch.randn_like(x)# shape=(n_paths, D)
            paths.append(x.numpy().copy())

    # axis=1, so that the first axis indexes the paths (n_paths, N*K+1, D).
    return np.stack(paths, axis=1)                                          # (n_paths, N*K+1, D)


def denoise_spacetime_curve(model, z, noise_schedule_fn, model_is_score_based):
    """Spacetime curve (x_t, t) -> (E[x0 | x_t], t): mu_x of the expectation parameter, i.e. the mean of the posterior p(x0|xt)"""
    _, x0_hat = expectation_parameter(model, z[:, :2].clone(), z[:, 2], noise_schedule_fn, model_is_score_based)
    return x0_hat.detach()