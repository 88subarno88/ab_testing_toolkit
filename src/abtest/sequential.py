"""Peeking simulation and group-sequential boundaries (alpha spending).

Peeking: if you run a fixed-horizon z-test every day and stop the first time
p < 0.05, the chance of a false positive across all looks is far above 5%.

Fix: use a stricter boundary at each look so that the *overall* type-I error
across all K looks is alpha. Two classic choices:
- Pocock: the same critical value at every look.
- O'Brien-Fleming: z_k = C * sqrt(K / k). Very strict early, close to the
  fixed-horizon 1.96 at the final look, so you lose almost no power.
Boundaries are calibrated by Monte Carlo on the joint distribution of the
interim z-statistics (a Brownian motion observed at K equally spaced times).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def interim_z_paths(n_sims: int, n_looks: int, users_per_look: int, p_a: float, p_b: float,
                    seed: int | None = 0) -> np.ndarray:
    """Simulate experiments and return the z-statistic at each look, shape (n_sims, n_looks).

    Each look adds `users_per_look` users to each group; z is the pooled two-proportion
    z-test on all data collected so far.
    """
    rng = np.random.default_rng(seed)
    xa = rng.binomial(users_per_look, p_a, (n_sims, n_looks)).cumsum(axis=1)
    xb = rng.binomial(users_per_look, p_b, (n_sims, n_looks)).cumsum(axis=1)
    n = users_per_look * np.arange(1, n_looks + 1)
    pa, pb = xa / n, xb / n
    pool = (xa + xb) / (2 * n)
    se = np.sqrt(pool * (1 - pool) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pb - pa) / se, 0.0)
    return z


def group_sequential_boundaries(n_looks: int, alpha: float = 0.05, kind: str = "obf",
                                n_mc: int = 400_000, seed: int | None = 12345) -> np.ndarray:
    """Two-sided critical z-values for each of `n_looks` equally spaced looks.

    kind: "obf" (O'Brien-Fleming), "pocock", or "naive" (1.96 every look, for comparison).
    """
    if kind == "naive":
        return np.full(n_looks, stats.norm.ppf(1 - alpha / 2))
    rng = np.random.default_rng(seed)
    k = np.arange(1, n_looks + 1)
    # Under H0, Z_k = S_k / sqrt(k) where S_k is a sum of k iid N(0,1) increments.
    z = rng.standard_normal((n_mc, n_looks)).cumsum(axis=1) / np.sqrt(k)
    if kind == "pocock":
        c = np.quantile(np.abs(z).max(axis=1), 1 - alpha)
        return np.full(n_looks, c)
    if kind == "obf":
        c = np.quantile((np.abs(z) * np.sqrt(k / n_looks)).max(axis=1), 1 - alpha)
        return c * np.sqrt(n_looks / k)
    raise ValueError(f"unknown kind: {kind}")


def obf_spending(t, alpha: float = 0.05):
    """Lan-DeMets O'Brien-Fleming-type alpha spending function: alpha spent by information fraction t."""
    t = np.asarray(t, float)
    return 2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t))


@dataclass
class PeekingResult:
    n_sims: int
    n_looks: int
    fpr_fixed_horizon: float      # test once, at the end
    fpr_peeking: float            # stop at first look with |z| > 1.96
    fpr_obf: float                # stop at first look crossing O'Brien-Fleming boundary
    fpr_pocock: float
    fpr_by_look: np.ndarray       # cumulative false-positive rate when peeking up to look k
    boundaries_obf: np.ndarray
    boundaries_pocock: np.ndarray


def simulate_peeking(n_sims: int = 1000, n_looks: int = 20, users_per_look: int = 500,
                     p: float = 0.2, alpha: float = 0.05, seed: int | None = 0) -> PeekingResult:
    """Run `n_sims` A/A tests (no true effect) and check the result after every look."""
    z = np.abs(interim_z_paths(n_sims, n_looks, users_per_look, p, p, seed))
    naive = stats.norm.ppf(1 - alpha / 2)
    obf = group_sequential_boundaries(n_looks, alpha, "obf")
    poc = group_sequential_boundaries(n_looks, alpha, "pocock")
    crossed_naive = z > naive
    return PeekingResult(
        n_sims=n_sims,
        n_looks=n_looks,
        fpr_fixed_horizon=float(crossed_naive[:, -1].mean()),
        fpr_peeking=float(crossed_naive.any(axis=1).mean()),
        fpr_obf=float((z > obf).any(axis=1).mean()),
        fpr_pocock=float((z > poc).any(axis=1).mean()),
        fpr_by_look=np.maximum.accumulate(crossed_naive, axis=1).mean(axis=0),
        boundaries_obf=obf,
        boundaries_pocock=poc,
    )


def sequential_power(n_sims: int, n_looks: int, users_per_look: int, p_a: float, p_b: float,
                     boundaries: np.ndarray, seed: int | None = 1) -> tuple[float, float]:
    """Power and average stopping look (as a fraction of the max sample) for given boundaries."""
    z = np.abs(interim_z_paths(n_sims, n_looks, users_per_look, p_a, p_b, seed))
    crossed = z > boundaries
    hit = crossed.any(axis=1)
    stop = np.where(hit, crossed.argmax(axis=1) + 1, n_looks)
    return float(hit.mean()), float(stop.mean() / n_looks)
