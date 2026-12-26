"""Sanity checks: Sample Ratio Mismatch and pre-period covariate balance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SRMResult:
    observed: dict
    expected: dict
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.threshold

    def summary(self) -> str:
        obs = ", ".join(f"{k}={v:,}" for k, v in self.observed.items())
        verdict = "SRM DETECTED" if self.mismatch else "no SRM"
        return f"{verdict}: {obs} (chi2={self.chi2:.2f}, p={self.p_value:.4g}, threshold={self.threshold})"


def srm_check(counts: dict, expected_ratio: dict | None = None, threshold: float = 0.001) -> SRMResult:
    """Chi-square goodness-of-fit test of observed group sizes vs the planned split.

    counts: {"control": 50123, "treatment": 49877}
    expected_ratio: {"control": 0.5, "treatment": 0.5}; defaults to an equal split.
    threshold: SRM tests conventionally use a strict alpha (0.001) because they
        are run on every experiment and a false alarm blocks a launch.
    """
    groups = list(counts)
    obs = np.array([counts[g] for g in groups], dtype=float)
    if expected_ratio is None:
        ratio = np.full(len(groups), 1 / len(groups))
    else:
        ratio = np.array([expected_ratio[g] for g in groups], dtype=float)
        ratio = ratio / ratio.sum()
    exp = ratio * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return SRMResult(
        observed={g: int(c) for g, c in zip(groups, obs)},
        expected={g: float(e) for g, e in zip(groups, exp)},
        chi2=float(chi2),
        p_value=float(p),
        threshold=threshold,
    )


def balance_check(df: pd.DataFrame, group_col: str, covariates: list[str],
                  control: str, treatment: str) -> pd.DataFrame:
    """Pre-period balance: standardized mean difference (SMD) and Welch t-test per covariate.

    |SMD| > 0.1 is the usual rule of thumb for meaningful imbalance.
    """
    a = df[df[group_col] == control]
    b = df[df[group_col] == treatment]
    rows = []
    for c in covariates:
        xa, xb = a[c].dropna().astype(float), b[c].dropna().astype(float)
        pooled_sd = np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
        smd = (xb.mean() - xa.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        p = stats.ttest_ind(xa, xb, equal_var=False).pvalue
        rows.append({"covariate": c, "mean_control": xa.mean(), "mean_treatment": xb.mean(),
                     "smd": smd, "p_value": p, "imbalanced": abs(smd) > 0.1})
    return pd.DataFrame(rows)
