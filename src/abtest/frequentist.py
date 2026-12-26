"""Frequentist tests: two-proportion z-test and Welch t-test."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    mean_a: float
    mean_b: float
    diff: float          # B - A, absolute
    rel_lift: float      # (B - A) / A
    se: float
    ci_low: float
    ci_high: float
    stat: float
    p_value: float
    alpha: float

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha


def ztest_proportions(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> TestResult:
    """Two-sided z-test for p_B - p_A.

    The test statistic uses the pooled SE (correct under H0: p_A = p_B);
    the confidence interval uses the unpooled SE (correct under H1).
    """
    pa, pb = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    se = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    diff = pb - pa
    z = diff / se_pool if se_pool > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    zc = stats.norm.ppf(1 - alpha / 2)
    return TestResult(pa, pb, diff, diff / pa if pa else np.nan, se,
                      diff - zc * se, diff + zc * se, float(z), float(p), alpha)


def welch_ttest(a, b, alpha: float = 0.05) -> TestResult:
    """Welch t-test for mean(B) - mean(A) on a continuous metric."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    diff = b.mean() - a.mean()
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = diff / se
    p = 2 * stats.t.sf(abs(t), dof)
    tc = stats.t.ppf(1 - alpha / 2, dof)
    return TestResult(a.mean(), b.mean(), diff, diff / a.mean() if a.mean() else np.nan, se,
                      diff - tc * se, diff + tc * se, float(t), float(p), alpha)
