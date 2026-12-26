"""Power and sample-size calculations (normal approximation)."""
from __future__ import annotations

import math

from scipy import stats


def _z(alpha: float, two_sided: bool) -> float:
    return stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)


def _target_rate(baseline: float, mde: float, relative: bool) -> float:
    p2 = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < p2 < 1:
        raise ValueError(f"baseline + MDE gives an impossible rate: {p2}")
    return p2


def sample_size_proportions(baseline: float, mde: float, alpha: float = 0.05, power: float = 0.8,
                            relative: bool = True, two_sided: bool = True) -> int:
    """Users needed *per group* to detect a change in a conversion rate.

    baseline: control rate, e.g. 0.19
    mde: minimum detectable effect; relative (0.05 = +5%) or absolute (0.01 = +1pp)
    """
    p1 = baseline
    p2 = _target_rate(baseline, mde, relative)
    p_bar = (p1 + p2) / 2
    za, zb = _z(alpha, two_sided), stats.norm.ppf(power)
    num = (za * math.sqrt(2 * p_bar * (1 - p_bar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p2 - p1) ** 2)


def power_proportions(n_per_group: int, baseline: float, mde: float, alpha: float = 0.05,
                      relative: bool = True, two_sided: bool = True) -> float:
    """Power of a two-proportion z-test with n users per group."""
    p1 = baseline
    p2 = _target_rate(baseline, mde, relative)
    p_bar = (p1 + p2) / 2
    se0 = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_group)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    za = _z(alpha, two_sided)
    return float(stats.norm.cdf((abs(p2 - p1) - za * se0) / se1))


def mde_proportions(n_per_group: int, baseline: float, alpha: float = 0.05, power: float = 0.8,
                    two_sided: bool = True) -> float:
    """Smallest absolute lift detectable with n users per group (bisection on power)."""
    lo, hi = 1e-6, min(1 - baseline, 0.5) - 1e-6
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_proportions(n_per_group, baseline, mid, alpha, relative=False, two_sided=two_sided) < power:
            lo = mid
        else:
            hi = mid
    return hi


def sample_size_means(sd: float, mde: float, alpha: float = 0.05, power: float = 0.8,
                      two_sided: bool = True) -> int:
    """Users per group to detect an absolute change `mde` in a mean with std dev `sd`."""
    za, zb = _z(alpha, two_sided), stats.norm.ppf(power)
    return math.ceil(2 * ((za + zb) * sd / mde) ** 2)
