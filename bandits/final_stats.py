"""Seed-paired uncertainty estimates for the final report."""
import numpy as np


def paired_bootstrap(differences, rng, draws=20000, alpha=.05):
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError('paired differences require at least two seeds')
    sampled = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), *map(float, np.quantile(sampled, [alpha / 2, 1 - alpha / 2]))


def paired_signflip_p(differences, rng, draws=20000):
    """Monte Carlo two-sided paired randomization p-value under sign symmetry."""
    values = np.asarray(differences, dtype=float)
    observed = abs(values.mean())
    signs = rng.choice(np.array([-1., 1.]), size=(draws, len(values)))
    null_means = np.abs((signs * values).mean(axis=1))
    return float((1 + np.sum(null_means >= observed - 1e-12)) / (draws + 1))


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(running, 1.)
    return adjusted
