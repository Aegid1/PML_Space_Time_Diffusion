"""Gaussian spacetime geometry validation figure (Figure 4)."""
import numpy as np

from plotting.style import create_panels, save_cropped_figure


def plot_gaussian_geometry(estimates, curve, exact_curve, exact_energy, path):
    """Plot 1D Gaussian estimator convergence, spacetime geodesic, and optimization curve."""
    fig, axes = create_panels(["Estimator convergence", "Gaussian geodesic", "Curve optimization"])
    counts = np.array([row[0] for row in estimates], dtype=float)
    errors = np.array([row[2] for row in estimates], dtype=float)
    axes[0].loglog(counts, errors, "o-", label="Estimated")
    axes[0].loglog(counts, errors[0] * (counts[0] / counts) ** 2, "--", color="0.35", label=r"$O(N^{-2})$")
    axes[0].set(xlabel="Curve points $N$", ylabel="Relative error")
    axes[0].set_xticks(counts, [f"{int(n)}" for n in counts])
    axes[0].minorticks_off()
    axes[0].legend(frameon=False)

    pts = curve.points.detach().cpu().numpy()
    exact = np.asarray(exact_curve.detach().cpu())
    t_min = float(pts[0, 1])
    t_max = float(max(pts[:, 1].max(), exact[:, 1].max()))
    t_span = t_max - t_min
    x_lo, x_hi = t_min - 0.12 * t_span, t_max + 0.16 * t_span
    axes[1].plot([pts[0, 1], pts[-1, 1]], [pts[0, 0], pts[-1, 0]], color="0.35", linestyle=":", label="Straight init")
    axes[1].plot(pts[:, 1], pts[:, 0], label="Spline")
    axes[1].plot(exact[:, 1], exact[:, 0], "--", color="#EF7175", label="Exact")
    axes[1].set(xlim=(x_lo, x_hi), ylim=(-1.15, 1.15), xlabel=r"Time $t$", ylabel=r"Position $x_t$")
    axes[1].legend(loc="center left", bbox_to_anchor=(0.13, 0.5), frameon=False)

    axes[2].plot(np.arange(len(curve.energies)), curve.energies, label="Spline")
    axes[2].axhline(exact_energy, color="#EF7175", linestyle="--", label="Exact")
    axes[2].set(xlabel="Optimizer step", ylabel="Estimated curve energy")
    axes[2].legend(frameon=False)
    save_cropped_figure(fig, path)
