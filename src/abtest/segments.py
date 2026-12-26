"""Heterogeneous treatment effects by segment, with multiple-comparison correction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .frequentist import welch_ttest, ztest_proportions


def segment_effects(df: pd.DataFrame, group_col: str, metric_col: str, segment_col: str,
                    control: str, treatment: str, alpha: float = 0.05,
                    correction: str = "holm") -> pd.DataFrame:
    """Lift and p-value per segment, plus p-values adjusted for testing many segments.

    With k segments at alpha = 0.05 the chance of at least one false "win" is
    1 - 0.95^k (about 23% for k = 5). `correction` is any statsmodels method:
    "holm" / "bonferroni" control the family-wise error rate, "fdr_bh" controls
    the false discovery rate.

    Only segment on variables fixed *before* assignment. Segmenting on something
    the treatment can change (e.g. engagement measured after launch) mixes the
    effect with selection and the per-segment lifts are biased.
    """
    rows = []
    for seg, d in df.groupby(segment_col, observed=True):
        a = d.loc[d[group_col] == control, metric_col].astype(float).to_numpy()
        b = d.loc[d[group_col] == treatment, metric_col].astype(float).to_numpy()
        if len(a) < 2 or len(b) < 2:
            continue
        if np.isin(np.unique(np.concatenate([a, b])), [0, 1]).all():
            r = ztest_proportions(int(a.sum()), len(a), int(b.sum()), len(b), alpha)
        else:
            r = welch_ttest(a, b, alpha)
        rows.append({"segment": seg, "n_control": len(a), "n_treatment": len(b),
                     "mean_control": r.mean_a, "mean_treatment": r.mean_b, "diff": r.diff,
                     "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    reject, p_adj, _, _ = multipletests(out["p_value"], alpha=alpha, method=correction)
    out["p_adjusted"] = p_adj
    out["significant_raw"] = out["p_value"] < alpha
    out["significant_adjusted"] = reject
    return out
