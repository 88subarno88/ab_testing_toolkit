"""Bootstrap distribution of the difference in means between two groups."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BootstrapResult:
    diffs: np.ndarray
    observed_diff: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def prob_b_better(self) -> float:
        return float((self.diffs > 0).mean())


def _is_binary(x: np.ndarray) -> bool:
    return np.isin(np.unique(x), [0, 1]).all()


def bootstrap_diff(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int | None = 0,
                   chunk: int = 500) -> BootstrapResult:
    """Percentile bootstrap for mean(B) - mean(A).

    For 0/1 metrics the resampled mean is exactly Binomial(n, p_hat) / n, so we draw
    that directly instead of resampling every row (same distribution, ~1000x faster).
    The p-value is the two-sided bootstrap p-value: how often the centred bootstrap
    distribution is at least as extreme as the observed difference.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = b.mean() - a.mean()

    if _is_binary(a) and _is_binary(b):
        ma = rng.binomial(len(a), a.mean(), n_boot) / len(a)
        mb = rng.binomial(len(b), b.mean(), n_boot) / len(b)
        diffs = mb - ma
    else:
        parts = []
        for start in range(0, n_boot, chunk):
            k = min(chunk, n_boot - start)
            ma = a[rng.integers(0, len(a), (k, len(a)))].mean(axis=1)
            mb = b[rng.integers(0, len(b), (k, len(b)))].mean(axis=1)
            parts.append(mb - ma)
        diffs = np.concatenate(parts)

    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    centred = diffs - diffs.mean()
    p = float((np.abs(centred) >= abs(obs)).mean())
    return BootstrapResult(diffs, float(obs), float(lo), float(hi), max(p, 1 / n_boot))
