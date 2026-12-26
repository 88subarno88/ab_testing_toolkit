import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from abtest import (beta_binomial, bootstrap_diff, cuped_compare, group_sequential_boundaries,
                    mde_proportions, power_proportions, run_readout, sample_size_means,
                    sample_size_proportions, segment_effects, simulate_peeking, simulate_pre_post,
                    srm_check, welch_ttest, ztest_proportions)


# ---------- SRM ----------
def test_srm_balanced_passes():
    r = srm_check({"a": 50_000, "b": 50_050})
    assert not r.mismatch and r.p_value > 0.5


def test_srm_detects_mismatch():
    r = srm_check({"a": 50_000, "b": 51_500})
    assert r.mismatch


def test_srm_respects_planned_ratio():
    assert not srm_check({"a": 9_000, "b": 1_000}, {"a": 0.9, "b": 0.1}).mismatch
    assert srm_check({"a": 9_000, "b": 1_000}).mismatch


# ---------- power ----------
def test_sample_size_close_to_statsmodels():
    n = sample_size_proportions(0.20, 0.10, relative=True)  # 20% -> 22%
    h = proportion_effectsize(0.22, 0.20)
    ref = NormalIndPower().solve_power(h, alpha=0.05, power=0.8)
    assert abs(n - ref) / ref < 0.02


def test_power_roundtrip():
    n = sample_size_proportions(0.19, 0.01, relative=False)
    assert power_proportions(n, 0.19, 0.01, relative=False) == pytest.approx(0.8, abs=0.005)
    assert mde_proportions(n, 0.19) == pytest.approx(0.01, rel=0.01)


def test_sample_size_means_textbook():
    # 2 * (1.96 + 0.8416)^2 * (sd/mde)^2 with sd/mde = 1 -> 15.7 -> 16
    assert sample_size_means(1.0, 1.0) == 16


# ---------- frequentist ----------
def test_ztest_matches_statsmodels():
    r = ztest_proportions(850, 4_000, 920, 4_000)
    z, p = proportions_ztest([920, 850], [4_000, 4_000])
    assert r.stat == pytest.approx(z) and r.p_value == pytest.approx(p)
    assert r.ci_low < r.diff < r.ci_high


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 300), rng.normal(0.2, 2, 500)
    r = welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert r.stat == pytest.approx(ref.statistic) and r.p_value == pytest.approx(ref.pvalue)


# ---------- bootstrap & bayes ----------
def test_bootstrap_binary_ci_matches_normal():
    rng = np.random.default_rng(0)
    a, b = rng.binomial(1, 0.20, 20_000), rng.binomial(1, 0.21, 20_000)
    boot = bootstrap_diff(a, b, n_boot=20_000)
    z = ztest_proportions(a.sum(), len(a), b.sum(), len(b))
    assert boot.ci_low == pytest.approx(z.ci_low, abs=1e-3)
    assert boot.ci_high == pytest.approx(z.ci_high, abs=1e-3)


def test_bootstrap_continuous_path():
    rng = np.random.default_rng(0)
    boot = bootstrap_diff(rng.normal(0, 1, 400), rng.normal(1, 1, 400), n_boot=1_000)
    assert boot.ci_low > 0.7 and boot.p_value <= 0.01


def test_bayes_symmetric_when_equal():
    r = beta_binomial(1_000, 5_000, 1_000, 5_000)
    assert r.prob_b_better == pytest.approx(0.5, abs=0.01)
    assert r.expected_loss_a == pytest.approx(r.expected_loss_b, rel=0.05)


def test_bayes_clear_winner():
    r = beta_binomial(1_000, 5_000, 1_200, 5_000)
    assert r.prob_b_better > 0.999 and r.expected_loss_b < 1e-5


# ---------- CUPED ----------
def test_cuped_unbiased_and_reduces_variance():
    rho = 0.7
    df = simulate_pre_post(20_000, effect=0.5, rho=rho, seed=3)
    a, b = df[df.group == "control"], df[df.group == "treatment"]
    c = cuped_compare(a.metric, a.pre_metric, b.metric, b.pre_metric)
    assert c.adjusted.diff == pytest.approx(0.5, abs=0.05)
    assert c.variance_reduction == pytest.approx(rho ** 2, abs=0.03)
    assert c.adjusted.se < c.raw.se


def test_cuped_estimates_stay_unbiased_over_many_sims():
    diffs = []
    for s in range(200):
        df = simulate_pre_post(500, effect=1.0, rho=0.6, seed=s)
        a, b = df[df.group == "control"], df[df.group == "treatment"]
        diffs.append(cuped_compare(a.metric, a.pre_metric, b.metric, b.pre_metric).adjusted.diff)
    assert np.mean(diffs) == pytest.approx(1.0, abs=0.05)


# ---------- sequential ----------
def test_boundaries_shape():
    obf = group_sequential_boundaries(5, kind="obf")
    poc = group_sequential_boundaries(5, kind="pocock")
    assert np.all(np.diff(obf) < 0)              # strict early, looser late
    assert obf[-1] == pytest.approx(2.04, abs=0.03)  # textbook OBF K=5 final boundary
    assert poc[0] == pytest.approx(2.41, abs=0.03)   # textbook Pocock K=5


def test_peeking_inflates_and_fix_controls():
    r = simulate_peeking(n_sims=2_000, n_looks=20, users_per_look=500, seed=0)
    assert r.fpr_fixed_horizon == pytest.approx(0.05, abs=0.015)
    assert r.fpr_peeking > 0.15
    assert r.fpr_obf == pytest.approx(0.05, abs=0.015)
    assert r.fpr_pocock == pytest.approx(0.05, abs=0.015)


# ---------- segments ----------
def test_segment_correction_is_stricter():
    rng = np.random.default_rng(0)
    n = 40_000
    df = pd.DataFrame({"group": rng.choice(["c", "t"], n), "seg": rng.integers(0, 10, n),
                       "y": rng.binomial(1, 0.3, n)})
    out = segment_effects(df, "group", "y", "seg", "c", "t")
    assert len(out) == 10
    assert (out.p_adjusted >= out.p_value - 1e-12).all()


# ---------- readout ----------
def _binary_df(pa, pb, n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"user_id": np.arange(2 * n), "group": np.repeat(["control", "treatment"], n),
                         "metric": np.r_[rng.binomial(1, pa, n), rng.binomial(1, pb, n)]})


def test_readout_ship():
    r = run_readout(_binary_df(0.20, 0.23, 10_000))
    assert r.decision == "SHIP" and r.metric_type == "binary"


def test_readout_no_effect():
    r = run_readout(_binary_df(0.20, 0.20, 10_000, seed=5))
    assert r.decision == "DON'T SHIP" and r.mde_abs is not None


def test_readout_flags_srm():
    df = _binary_df(0.20, 0.23, 10_000)
    df = df.drop(df[df.group == "treatment"].index[:800])
    assert run_readout(df).decision == "INVESTIGATE"


def test_readout_cuped_and_duplicates():
    df = simulate_pre_post(5_000, effect=0.3, rho=0.8, seed=1)
    df = pd.concat([df, df.head(10)])
    r = run_readout(df, pre_col="pre_metric")
    assert r.cuped is not None and r.cuped.variance_reduction > 0.5
    assert any("duplicate" in w for w in r.warnings)
    assert r.decision == "SHIP"


def test_readout_lower_is_better():
    r = run_readout(_binary_df(0.20, 0.17, 10_000), higher_is_better=True)
    assert r.decision == "DON'T SHIP"
    r = run_readout(_binary_df(0.20, 0.17, 10_000), higher_is_better=False)
    assert r.decision == "SHIP"
