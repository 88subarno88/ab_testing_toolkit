"""abtest: a small toolkit for analysing A/B tests correctly."""
from .bayes import beta_binomial, normal_means
from .bootstrap import bootstrap_diff
from .cuped import cuped_adjust, cuped_compare, cuped_theta, simulate_pre_post
from .frequentist import welch_ttest, ztest_proportions
from .power import mde_proportions, power_proportions, sample_size_means, sample_size_proportions
from .readout import Readout, run_readout
from .segments import segment_effects
from .sequential import (group_sequential_boundaries, obf_spending, sequential_power,
                         simulate_peeking)
from .srm import balance_check, srm_check

__all__ = [
    "beta_binomial", "normal_means", "bootstrap_diff", "cuped_adjust", "cuped_compare", "cuped_theta",
    "simulate_pre_post", "welch_ttest", "ztest_proportions", "mde_proportions", "power_proportions",
    "sample_size_means", "sample_size_proportions", "Readout", "run_readout", "segment_effects",
    "group_sequential_boundaries", "obf_spending", "sequential_power", "simulate_peeking",
    "balance_check", "srm_check",
]
__version__ = "0.1.0"
