"""Shared distributional comparison metrics (Jensen-Shannon divergence and PMF error)."""
import numpy as np


def probability_metrics(reference, empirical):
    """Natural-log JS divergence and reference-weighted PMF MSE in (kBT)^2."""
    reference = np.asarray(reference, dtype=np.float64)
    empirical = np.asarray(empirical, dtype=np.float64)
    mixture = 0.5 * (reference + empirical)
    p, q = reference > 0, empirical > 0
    js = 0.5 * (
        np.sum(reference[p] * np.log(reference[p] / mixture[p]))
        + np.sum(empirical[q] * np.log(empirical[q] / mixture[q]))
    )
    log_ratio = np.log(reference[p]) - np.log(np.where(empirical[p] > 0, empirical[p], 1e-6))
    pmf = np.sum(reference[p] * log_ratio**2)
    return {"js_divergence_nats": float(js), "pmf_weighted_mse_kbt_squared": float(pmf)}
