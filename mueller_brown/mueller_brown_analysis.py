"""Grids, basin populations and the minimum energy path."""
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import root
from mueller_brown.mueller_brown_potential import MB_MINIMA, MB_SADDLES, mueller_brown_potential, mueller_brown_force


def make_grid(x_range, y_range, n):
    """Regular meshgrid of shape (n, n)"""
    x = torch.linspace(*x_range, n)
    y = torch.linspace(*y_range, n)
    return torch.meshgrid(x, y, indexing="ij")



def grid_to_points(X, Y):
    """Flattens meshgrid tensors into 2-dim tensor with points of shape (n_x * n_y, 2)."""
    return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)



def evaluate_on_grid(fn, X, Y):
    """Evaluates a function of points (N, 2) -> (N,) on a meshgrid and returns the values in grid shape."""
    return fn(grid_to_points(X, Y)).reshape(X.shape).detach()



def boltzmann_probabilities(points, kT):
    """
    Calculates Boltzmann probabilities 1/Z * exp(-U(x, y) / k_B T) of Mueller-Brown potential.

    Returns
    -------
    torch.tensor
        tensor of shape (n_points,) that contains the boltzmann probabilities for all points of a grid
    """
    u = mueller_brown_potential(points)
    boltzmann_values = torch.exp(-u / kT)
    return boltzmann_values / torch.sum(boltzmann_values)



def boltzmann_state_fractions(kT, minima=MB_MINIMA, x_range=(-1.8, 1.1), y_range=(-0.5, 2.0), n_grid=400):
    """
    Expected fractions of the metastable states under the Boltzmann distribution, obtained by numerical
    integration on a regular grid. Each grid point is assigned to its nearest minimum, i.e. with the same
    rule as the simulation samples. The grid should cover practically all probability mass.

    Returns
    -------
    torch.tensor
        tensor of shape (n_states,) that sums to 1
    """
    X, Y = make_grid(x_range, y_range, n_grid)
    points = grid_to_points(X, Y)

    weights = boltzmann_probabilities(points, kT)
    states = assign_states(points, minima)
    return torch.bincount(states, weights=weights)



def assign_states(points, minima=MB_MINIMA):
    """
    Assigns each point of shape (N, 2) to the index of its nearest minimum out of the 3 minima that are stored in the
    torch tensor with shape (3, 2).
    """
    return torch.cdist(points.detach(), minima).argmin(dim=1)



def minimum_energy_path(launch_distance=1e-5, minimum_tolerance=1e-7, max_step=5e-4):
    """Join four saddle-to-minimum gradient-flow branches into the A--C--B MEP."""

    # NumPy conversion is confined to the SciPy interface; force evaluations use the shared potential.
    def force(point):
        return mueller_brown_force(torch.as_tensor(point, dtype=torch.float64).reshape(1, 2))[0].numpy()

    def hessian(point):
        point = torch.as_tensor(point, dtype=torch.float64)
        return torch.autograd.functional.hessian(lambda value: mueller_brown_potential(value.reshape(1, 2)).sum(), point).numpy()

    def refine(point):
        result = root(force, point.double().numpy(), jac=lambda value: -hessian(value), tol=1e-11)
        return result.x

    minima = np.stack([refine(point) for point in MB_MINIMA])
    saddles = np.stack([refine(point) for point in MB_SADDLES])

    branches, branch_metadata = {}, []
    for saddle_index, saddle in enumerate(saddles):
        _, eigenvectors = np.linalg.eigh(hessian(saddle))
        for sign in [-1, 1]:
            initial = saddle + sign * launch_distance * eigenvectors[:, 0]

            def reached_minimum(time, point):
                return np.linalg.norm(minima - point, axis=1).min() - minimum_tolerance

            reached_minimum.terminal = True
            reached_minimum.direction = -1
            solution = solve_ivp(lambda time, point: force(point), (0, 0.5), initial, method="DOP853", rtol=1e-10, atol=1e-12, max_step=max_step, events=reached_minimum)
            state = int(np.linalg.norm(minima - solution.y[:, -1], axis=1).argmin())
            points = np.vstack([saddle, solution.y.T, minima[state]])
            energy = mueller_brown_potential(torch.from_numpy(points)).numpy()
            branches[saddle_index, state] = points
            branch_metadata.append({"saddle_index": saddle_index, "minimum_index": state,
                                    "n_points": len(points), "endpoint_distance": float(np.linalg.norm(solution.y[:, -1] - minima[state])),
                                    "maximum_energy_increase": float(np.maximum(np.diff(energy), 0).max())})

    # Include the refined stationary points exactly; connecting pieces are shorter than
    # launch_distance at saddles and minimum_tolerance at minima, with no curve smoothing.
    pieces = [branches[0, 0][::-1], branches[0, 2][1:], branches[1, 2][-2::-1], branches[1, 1][1:]]
    path = np.vstack(pieces).copy()
    stationary_residuals = [float(np.linalg.norm(force(point))) for point in np.vstack([minima, saddles])]
    metadata = {"definition": "steepest-descent branches from first-order saddles, joined into the A-C-B route",
                "method": "analytic force, float64 stationary-point refinement, DOP853 gradient flow",
                "sequence": [0, 2, 1], "sequence_labels": ["A", "C", "B"], "minima": minima.tolist(), "saddles": saddles.tolist(),
                "launch_distance": launch_distance, "minimum_tolerance": minimum_tolerance, "max_step": max_step,
                "rtol": 1e-10, "atol": 1e-12, "n_points": len(path), "branches": branch_metadata,
                "maximum_stationary_force_residual": max(stationary_residuals), "parameterization": "orientation only; no physical time", "smoothing": "none"}
    return torch.from_numpy(path), metadata



def running_state_fractions(states, n_states):
    """
    Calculates the fraction of samples that lie in each state for every timestep n.

    Returns
    -------
    torch.tensor
        tensor of shape (n_samples, n_states)
    """

    n = torch.arange(1, len(states) + 1)

    # calculates the cumulative counts for every timestep
    state_counts = [(states == k).cumsum(dim=0) for k in range(n_states)]
    state_counts_tensor = torch.stack(state_counts, dim=1) # shape=[n_samples, n_states]
    state_fractions = state_counts_tensor / n[:, None]

    return state_fractions



def vp_coefficients(vp, timesteps):
    """
    Coefficients for the VP noise process:
    alpha_t = exp(-1/2 int_0^t beta(s) ds) and sigma_t = sqrt(1 - alpha_t^2).
    """
    alphas = torch.exp(vp.log_mean_coeff(timesteps))
    sigmas = vp.std(timesteps)
    return alphas, sigmas

