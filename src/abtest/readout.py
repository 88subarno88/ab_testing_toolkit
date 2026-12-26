"""One-call experiment readout: sanity checks, three analyses and a ship decision."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bayes import BayesResult, beta_binomial, normal_means
from .bootstrap import BootstrapResult, bootstrap_diff
from .cuped import CupedComparison, cuped_compare
from .frequentist import TestResult, welch_ttest, ztest_proportions
from .power import mde_proportions
from .srm import SRMResult, balance_check, srm_check


@dataclass
class Readout:
    control: str
    treatment: str
    n_control: int
    n_treatment: int
    metric_type: str                      # "binary" or "continuous"
    srm: SRMResult
    frequentist: TestResult               # primary test (CUPED-adjusted when a pre-metric is given)
    frequentist_raw: TestResult
    bootstrap: BootstrapResult
    bayes: BayesResult
    cuped: CupedComparison | None
    balance: pd.DataFrame | None
    mde_abs: float | None                 # detectable absolute lift at 80% power (binary only)
    decision: str
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _pick_labels(groups: list[str], control: str | None, treatment: str | None) -> tuple[str, str]:
    if control and treatment:
        return control, treatment
    lowered = {g.lower(): g for g in groups}
    for c in ("control", "a", "gate_30", "baseline"):
        if c in lowered:
            ctrl = lowered[c]
            return ctrl, next(g for g in groups if g != ctrl)
    return groups[0], groups[1]


def run_readout(df: pd.DataFrame, group_col: str = "group", metric_col: str = "metric",
                pre_col: str | None = None, user_col: str | None = "user_id",
                control: str | None = None, treatment: str | None = None,
                alpha: float = 0.05, expected_ratio: dict | None = None,
                higher_is_better: bool = True, prob_threshold: float = 0.95,
                srm_threshold: float = 0.001, n_boot: int = 5_000, seed: int = 0) -> Readout:
    warnings: list[str] = []
    df = df.copy()

    if user_col and user_col in df:
        dups = int(df[user_col].duplicated().sum())
        if dups:
            warnings.append(f"{dups:,} duplicate {user_col} rows found; kept the first row per user. "
                            "Users in both groups break randomization.")
            df = df.drop_duplicates(user_col, keep="first")

    missing = int(df[metric_col].isna().sum())
    if missing:
        warnings.append(f"{missing:,} rows with a missing metric were dropped.")
        df = df.dropna(subset=[metric_col])

    df[group_col] = df[group_col].astype(str)
    groups = sorted(df[group_col].unique())
    if len(groups) != 2:
        raise ValueError(f"Expected exactly 2 groups, found {len(groups)}: {groups}")
    ctrl, trt = _pick_labels(groups, control, treatment)

    y = df[metric_col]
    if y.dtype == bool:
        y = y.astype(int)
    df[metric_col] = y.astype(float)
    a = df.loc[df[group_col] == ctrl, metric_col].to_numpy()
    b = df.loc[df[group_col] == trt, metric_col].to_numpy()
    binary = bool(np.isin(np.unique(df[metric_col]), [0, 1]).all())

    # 1. Sanity: sample ratio mismatch
    exp = {ctrl: expected_ratio[ctrl], trt: expected_ratio[trt]} if expected_ratio else None
    srm = srm_check({ctrl: len(a), trt: len(b)}, exp, srm_threshold)

    # 2. Frequentist (raw)
    if binary:
        raw = ztest_proportions(int(a.sum()), len(a), int(b.sum()), len(b), alpha)
    else:
        raw = welch_ttest(a, b, alpha)

    # 3. CUPED if a pre-period covariate is available
    cup, bal, primary = None, None, raw
    if pre_col and pre_col in df:
        pre_ok = df[pre_col].notna()
        if (~pre_ok).any():
            warnings.append(f"{int((~pre_ok).sum()):,} rows without {pre_col} were excluded from CUPED.")
        d = df[pre_ok]
        da, db = d[d[group_col] == ctrl], d[d[group_col] == trt]
        cup = cuped_compare(da[metric_col], da[pre_col], db[metric_col], db[pre_col], alpha)
        primary = cup.adjusted
        bal = balance_check(d, group_col, [pre_col], ctrl, trt)
        if bal["imbalanced"].any():
            warnings.append(f"Pre-period imbalance on {pre_col} (|SMD| > 0.1): randomization may be broken.")

    # 4. Bootstrap (raw metric, distribution of the difference)
    boot = bootstrap_diff(a, b, n_boot=n_boot, alpha=alpha, seed=seed)

    # 5. Bayesian
    if binary and cup is None:
        bay = beta_binomial(int(a.sum()), len(a), int(b.sum()), len(b), seed=seed)
    else:
        se_a = primary.se / np.sqrt(2)  # split the SE of the difference evenly; only the diff matters
        bay = normal_means(primary.mean_a, se_a, primary.mean_b, se_a, seed=seed)

    mde = mde_proportions(min(len(a), len(b)), raw.mean_a, alpha) if binary and 0 < raw.mean_a < 1 else None

    # 6. Decision
    sign = 1 if higher_is_better else -1
    good_dir = sign * primary.diff > 0
    p_better = bay.prob_b_better if higher_is_better else 1 - bay.prob_b_better
    reasons: list[str] = []
    if srm.mismatch:
        decision = "INVESTIGATE"
        reasons.append(f"Sample ratio mismatch (p = {srm.p_value:.2g}). Group sizes differ from the plan, "
                       "so the comparison may be biased. Find the cause before reading the metric.")
    elif primary.significant and good_dir and p_better >= prob_threshold:
        decision = "SHIP"
        reasons.append(f"Treatment is better: diff = {primary.diff:+.4g} "
                       f"(CI {primary.ci_low:+.4g} to {primary.ci_high:+.4g}), p = {primary.p_value:.3g}, "
                       f"P(treatment better) = {p_better:.1%}.")
    elif primary.significant and not good_dir:
        decision = "DON'T SHIP"
        reasons.append(f"Treatment is significantly worse: diff = {primary.diff:+.4g}, p = {primary.p_value:.3g}, "
                       f"P(treatment better) = {p_better:.1%}.")
    else:
        decision = "DON'T SHIP"
        reasons.append(f"No significant difference: diff = {primary.diff:+.4g} "
                       f"(CI {primary.ci_low:+.4g} to {primary.ci_high:+.4g}), p = {primary.p_value:.3g}. "
                       "Keep control unless the change has other benefits.")
        if mde is not None:
            reasons.append(f"With this sample the test could only reliably detect lifts of about "
                           f"±{mde:.4f} ({mde / raw.mean_a:.1%} relative).")
    if srm.p_value < 0.05 and not srm.mismatch:
        warnings.append(f"SRM p = {srm.p_value:.3g}: below 0.05 but above the strict {srm_threshold} threshold. "
                        "Worth a look at assignment logging.")

    return Readout(ctrl, trt, len(a), len(b), "binary" if binary else "continuous", srm, primary, raw,
                   boot, bay, cup, bal, mde, decision, reasons, warnings)
