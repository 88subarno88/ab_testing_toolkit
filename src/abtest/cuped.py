"""CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction.

y_adj = y - theta * (x - mean(x)),  theta = cov(x, y) / var(x)

x is a covariate measured *before* treatment (so it is independent of assignment).
The adjustment keeps the treatment effect unbiased and shrinks the variance by a
factor of (1 - rho^2), where rho = corr(x, y). It is the same thing as adding x
as a regressor in an OLS of y on the treatment dummy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .frequentist import TestResult, welch_ttest


def cuped_theta(y, x) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    vx = x.var(ddof=1)
    return float(np.cov(x, y, ddof=1)[0, 1] / vx) if vx > 0 else 0.0


def cuped_adjust(y, x, theta: float | None = None) -> tuple[np.ndarray, float]:
    """Return the CUPED-adjusted metric and theta. Theta is fitted on both groups pooled."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if theta is None:
        theta = cuped_theta(y, x)
    return y - theta * (x - x.mean()), theta


@dataclass
class CupedComparison:
    raw: TestResult
    adjusted: TestResult
    theta: float
    rho: float

    @property
    def variance_reduction(self) -> float:
        """1 - Var(diff_adjusted) / Var(diff_raw)."""
        return 1 - (self.adjusted.se / self.raw.se) ** 2

    @property
    def ci_shrinkage(self) -> float:
        return 1 - (self.adjusted.ci_high - self.adjusted.ci_low) / (self.raw.ci_high - self.raw.ci_low)

    @property
    def sample_size_saving(self) -> float:
        """Fraction fewer users needed for the same power (n scales with variance)."""
        return self.variance_reduction


def cuped_compare(y_a, x_a, y_b, x_b, alpha: float = 0.05) -> CupedComparison:
    y_a, x_a, y_b, x_b = (np.asarray(v, float) for v in (y_a, x_a, y_b, x_b))
    y, x = np.concatenate([y_a, y_b]), np.concatenate([x_a, x_b])
    y_adj, theta = cuped_adjust(y, x)
    raw = welch_ttest(y_a, y_b, alpha)
    adj = welch_ttest(y_adj[: len(y_a)], y_adj[len(y_a):], alpha)
    rho = float(np.corrcoef(x, y)[0, 1])
    return CupedComparison(raw, adj, theta, rho)


def simulate_pre_post(n_per_group: int = 10_000, effect: float = 0.5, rho: float = 0.7,
                      base_mean: float = 10.0, sd: float = 5.0, seed: int | None = 0) -> pd.DataFrame:
    """Simulated experiment with a pre-period metric correlated (rho) with the outcome.

    Ground truth: treatment adds `effect` to the outcome; the pre-period metric is untouched.
    """
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    pre = rng.normal(base_mean, sd, n)
    noise = rng.normal(0, sd, n)
    group = np.repeat(["control", "treatment"], n_per_group)
    post = base_mean + rho * (pre - base_mean) + np.sqrt(1 - rho ** 2) * noise
    post = post + np.where(group == "treatment", effect, 0.0)
    return pd.DataFrame({"user_id": np.arange(n), "group": group, "metric": post, "pre_metric": pre})
