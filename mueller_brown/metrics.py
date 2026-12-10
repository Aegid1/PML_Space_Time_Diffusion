"""Distribution and energy metrics for Müller–Brown (Milestone 1 tables, Milestone 2 errors along geodesics)."""
import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.special import logsumexp
import torch

from diffusion.schedules import VP
from mueller_brown.potential import MB_MINIMA, X_RANGE, Y_RANGE, compare_force_with_autograd, mueller_brown_potential

from model.model import Model
from mueller_brown.mueller_brown_potential import MB_MINIMA, compare_force_with_autograd, mueller_brown_potential
from simulation.langevin import load_trajectory


KT = 23.0
BINS = 60
SOURCE_RANGES = ((-4.0, 3.0), (-3.0, 4.0))
ENERGY_PMF_TIMES = (0.0, 0.02, 0.04, 0.10, 0.40, 1.0)


def probability_metrics(reference, empirical):
    """Natural-log JS divergence and reference-weighted PMF MSE in (kBT)^2."""
    reference = np.asarray(reference, dtype=np.float64)
    empirical = np.asarray(empirical, dtype=np.float64)
    mixture = 0.5 * (reference + empirical)
    p, q = reference > 0, empirical > 0
    js = 0.5 * (np.sum(reference[p] * np.log(reference[p] / mixture[p]))
                + np.sum(empirical[q] * np.log(empirical[q] / mixture[q])))
    log_ratio = np.log(reference[p]) - np.log(np.where(empirical[p] > 0, empirical[p], 1e-6))
    pmf = np.sum(reference[p] * log_ratio**2)
    return {"js_divergence_nats": float(js), "pmf_weighted_mse_kbt_squared": float(pmf)}


def state_populations(samples):
    """Fractions in the Euclidean nearest-minimum Voronoi regions A, B and C."""
    minima = MB_MINIMA.double().numpy()
    states = np.square(np.asarray(samples, dtype=np.float64)[:, None] - minima).sum(axis=-1).argmin(axis=1)
    return {name: float(np.mean(states == index)) for index, name in enumerate(("A", "B", "C"))}


def sampling_metrics(md, generated, bins=BINS):
    """Table 1: midpoint Boltzmann reference versus domain-conditioned ensembles."""
    x_edges, y_edges = np.linspace(*X_RANGE, bins + 1), np.linspace(*Y_RANGE, bins + 1)
    x, y = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2, indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel()])
    energy = mueller_brown_potential(torch.from_numpy(points)).numpy().reshape(x.shape) / KT
    reference = np.exp(-(energy - energy.min()))
    reference /= reference.sum()
    states = np.square(points[:, None] - MB_MINIMA.double().numpy()).sum(axis=-1).argmin(axis=1)
    populations = {name: float(reference.ravel()[states == index].sum()) for index, name in enumerate(("A", "B", "C"))}
    results = {"reference": {**probability_metrics(reference, reference), "populations_domain_conditioned": populations}}
    for name, samples in (("md", np.asarray(md)), ("diffusion", np.asarray(generated))):
        counts = np.histogram2d(*samples.T, bins=[x_edges, y_edges])[0]
        inside = ((samples[:, 0] >= X_RANGE[0]) & (samples[:, 0] <= X_RANGE[1])
                  & (samples[:, 1] >= Y_RANGE[0]) & (samples[:, 1] <= Y_RANGE[1]))
        results[name] = {**probability_metrics(reference, counts / counts.sum()),
                         "populations_domain_conditioned": state_populations(samples[inside]),
                         "populations_all_frames": state_populations(samples),
                         "n_outside": int(len(samples) - counts.sum())}
    return results


def midpoint_axis(bounds, spacing):
    count = int(round((bounds[1] - bounds[0]) / spacing))
    return bounds[0] + (np.arange(count) + 0.5) * spacing


def boltzmann_quadrature(spacing=0.01):
    """Source nodes and normalized integration masses on an expanded rectangle."""
    x, y = (midpoint_axis(bounds, spacing) for bounds in SOURCE_RANGES)
    X, Y = np.meshgrid(x, y, indexing="xy")
    points = torch.from_numpy(np.column_stack([X.ravel(), Y.ravel()]))
    energy = mueller_brown_potential(points).numpy().reshape(X.shape) / KT
    offset = float(energy.min())
    mass = np.exp(-(energy - offset)) * spacing**2
    partition = float(mass.sum())
    mass /= partition
    edge = np.zeros_like(mass, dtype=bool)
    edge[:5] = edge[-5:] = True
    edge[:, :5] = edge[:, -5:] = True
    return x, y, mass, float(np.log(partition) - offset), float(mass[edge].sum())


def reference_density(x, y, source_x, source_y, source_mass, log_partition, time, vp):
    """VP convolution p_t and dimensionless reference energy -log(p_t)."""
    t = torch.tensor(time, dtype=torch.float64)
    alpha = float(torch.exp(vp.log_mean_coeff(t)))
    variance = float(vp.variance(t))
    if time == 0.0:
        X, Y = np.meshgrid(x, y, indexing="xy")
        points = torch.from_numpy(np.column_stack([X.ravel(), Y.ravel()]))
        energy = mueller_brown_potential(points).numpy().reshape(X.shape) / KT + log_partition
        density = np.exp(-energy)
    else:
        normalizer = np.sqrt(2.0 * np.pi * variance)
        kernel_x = np.exp(-0.5 * (x[:, None] - alpha * source_x[None])**2 / variance) / normalizer
        kernel_y = np.exp(-0.5 * (y[:, None] - alpha * source_y[None])**2 / variance) / normalizer
        density = kernel_y @ source_mass @ kernel_x.T
        with np.errstate(divide="ignore"):
            energy = -np.log(density)
    return density, energy, alpha, float(np.sqrt(variance))


def learned_energy(model, x, y, time, batch_size=16384):
    X, Y = np.meshgrid(x, y, indexing="xy")
    points = torch.from_numpy(np.column_stack([X.ravel(), Y.ravel()])).float()
    with torch.no_grad():
        energies = [model.energy(batch, torch.full((len(batch),), time)).double().numpy() for batch in points.split(batch_size)]
    return np.concatenate(energies).reshape(X.shape)


def energy_metrics(model, source=None, times=ENERGY_PMF_TIMES, bins=BINS):
    """Table 2: normalized scalar-energy PMF errors, with a doubled-grid check."""
    source = boltzmann_quadrature() if source is None else source
    vp = VP()
    results = []
    for time in times:
        errors = []
        domain_integrals = []
        for resolution in (bins, 2 * bins):
            x_edges, y_edges = np.linspace(*X_RANGE, resolution + 1), np.linspace(*Y_RANGE, resolution + 1)
            x, y = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
            density, reference, alpha, sigma = reference_density(x, y, *source[:4], float(time), vp)
            energy = learned_energy(model, x, y, float(time))
            p = np.exp(-reference - logsumexp(-reference))
            q = np.exp(-energy - logsumexp(-energy))
            errors.append(probability_metrics(p, q)["pmf_weighted_mse_kbt_squared"])
            domain_integrals.append(float(density.sum() * (X_RANGE[1] - X_RANGE[0]) * (Y_RANGE[1] - Y_RANGE[0]) / resolution**2))
        results.append({"time": float(time), "pmf_weighted_mse_kbt_squared": errors[0],
                        "refined_pmf_weighted_mse_kbt_squared": errors[1], "alpha": alpha, "sigma": sigma,
                        "reference_integral_on_domain": domain_integrals[0],
                        "refinement_absolute_difference_kbt_squared": abs(errors[0] - errors[1])})
    return results


def evaluate(samples, generated, model):
    points = torch.rand(10000, 2, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    points = points * torch.tensor([2.9, 2.5], dtype=torch.float64) + torch.tensor([-1.8, -0.5], dtype=torch.float64)
    force_mae = {}
    for dtype in (torch.float32, torch.float64):
        _, force_mae[str(dtype)] = compare_force_with_autograd(points, dtype)
    return {"force_mae": force_mae, "sampling": sampling_metrics(samples.numpy(), generated.numpy()),
            "energy": energy_metrics(model)}


def density_modes(density, x, y, maximum_relative_energy=10.0):
    """Grid-resolved minima, using the same detector as the report."""
    radius = max(1, int(round(0.04 / float(x[1] - x[0]))))
    peaks = density == maximum_filter(density, size=2 * radius + 1, mode="constant")
    peaks &= density > density.max() * np.exp(-maximum_relative_energy)
    peaks[:radius] = peaks[-radius:] = False
    peaks[:, :radius] = peaks[:, -radius:] = False
    regions, count = label(peaks)
    modes = []
    for region in range(1, count + 1):
        indices = np.argwhere(regions == region)
        row, col = indices[np.argmax(density[indices[:, 0], indices[:, 1]])]
        modes.append({"x": float(x[col]), "y": float(y[row]), "relative_energy": float(-np.log(density[row, col] / density.max()))})
    return sorted(modes, key=lambda mode: mode["relative_energy"])


def free_energy_error_along(model, geo, vp, source=None, bins=BINS):
    """
    Pointwise PMF error at the points (x_s, t_s) of a geodesic, in kT (Milestone 2):
        dF(s) = log p_t(x_s) - log q_theta,t(x_s),
    analytic noised density (reference_density) vs. learned exp(-E_theta) (learned_energy), both normalized on the
    Milestone-1 grid. dF > 0: learned landscape too high there, dF < 0: too low. geo: dict with xy (N, 2), t (N,).
    """
    source = boltzmann_quadrature() if source is None else source
    x, y = ((e[1:] + e[:-1]) / 2 for e in (np.linspace(*r, bins + 1) for r in (X_RANGE, Y_RANGE)))
    errors = []
    for (px, py), t in zip(np.asarray(geo["xy"]), np.asarray(geo["t"])):
        px, py, t = np.array([px]), np.array([py]), float(t)
        log_p = -reference_density(px, py, *source[:4], t, vp)[1].item() - logsumexp(-reference_density(x, y, *source[:4], t, vp)[1])
        log_q = -learned_energy(model, px, py, t).item() - logsumexp(-learned_energy(model, x, y, t))
        errors.append(log_p - log_q)
    return np.array(errors)


if __name__ == "__main__":
    from model.model import Model

    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    data_dir = root / "data" / "mueller_brown"
    output = root / "results"
    output.mkdir(parents=True, exist_ok=True)
    model = Model(dim=2, hidden_dim=92, n_layers=3)
    model.load_state_dict(torch.load(data_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    samples, _, _, _, _ = load_trajectory(data_dir / "traj0.h5")
    generated = torch.from_numpy(np.load(data_dir / "figure_generated_samples.npy"))
    results = evaluate(samples, generated, model)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
