"""Bayesian readouts: Beta-Binomial for rates, normal approximation for means."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BayesResult:
    prob_b_better: float
    expected_loss_b: float   # expected loss (in metric units) if we ship B and B is actually worse
    expected_loss_a: float   # expected loss if we keep A and B is actually better
    lift_ci_low: float       # credible interval for B - A
    lift_ci_high: float
    samples_a: np.ndarray
    samples_b: np.ndarray

    @property
    def diff_samples(self) -> np.ndarray:
        return self.samples_b - self.samples_a


def beta_binomial(x_a: int, n_a: int, x_b: int, n_b: int, prior: tuple[float, float] = (1, 1),
                  draws: int = 200_000, cred: float = 0.95, seed: int | None = 0) -> BayesResult:
    """Posterior of each conversion rate is Beta(alpha + successes, beta + failures)."""
    rng = np.random.default_rng(seed)
    a0, b0 = prior
    sa = rng.beta(a0 + x_a, b0 + n_a - x_a, draws)
    sb = rng.beta(a0 + x_b, b0 + n_b - x_b, draws)
    return _summarise(sa, sb, cred)


def normal_means(mean_a: float, se_a: float, mean_b: float, se_b: float, draws: int = 200_000,
                 cred: float = 0.95, seed: int | None = 0) -> BayesResult:
    """Flat-prior posterior for continuous metrics: mean ~ N(sample mean, SE^2) (large-n CLT)."""
    rng = np.random.default_rng(seed)
    sa = rng.normal(mean_a, se_a, draws)
    sb = rng.normal(mean_b, se_b, draws)
    return _summarise(sa, sb, cred)


def _summarise(sa: np.ndarray, sb: np.ndarray, cred: float) -> BayesResult:
    d = sb - sa
    lo, hi = np.quantile(d, [(1 - cred) / 2, 1 - (1 - cred) / 2])
    return BayesResult(
        prob_b_better=float((d > 0).mean()),
        expected_loss_b=float(np.maximum(-d, 0).mean()),
        expected_loss_a=float(np.maximum(d, 0).mean()),
        lift_ci_low=float(lo),
        lift_ci_high=float(hi),
        samples_a=sa,
        samples_b=sb,
    )
