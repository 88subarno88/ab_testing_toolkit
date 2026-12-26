# A/B Testing Toolkit

A small Python toolkit and Streamlit app for analysing A/B tests correctly: sanity checks, power analysis,
three ways to read a result (frequentist, bootstrap, Bayesian), CUPED variance reduction and sequential
testing. Applied to the **Cookie Cats** mobile game experiment (90,189 players).

**Live app:** https://ab-testing-toolkit-88subarno88.streamlit.app

**Question:** did moving the first gate from level 30 to level 40 change player retention, and can we trust the result?

**Answer:** yes, it hurt. 7-day retention fell from 19.02% to 18.20% (−0.82pp, −4.3%, p = 0.0016,
P(gate_40 better) = 0.1%). Keep the gate at level 30. See [`memo.md`](memo.md).

## Headline results

| | Result |
|---|---|
| Cookie Cats 7-day retention | −0.82pp, 95% CI [−1.33, −0.31]pp, p = 0.0016 → **don't ship** |
| Cookie Cats 1-day retention | −0.59pp, p = 0.074 (not significant) |
| Sample ratio check | 44,700 vs 45,489, p = 0.009 (passes the 0.001 SRM rule, borderline) |
| CUPED (simulated, ρ = 0.7) | variance cut by **~49%** (46% over 1,000 simulations) → about half the users for the same power, estimate stays unbiased |
| Peeking (1,000 A/A tests, 20 daily looks) | false-positive rate **5% → 25%**; O'Brien-Fleming boundaries bring it back to 3.4% with ~2pp less power |
| Multiple comparisons (20 segments, A/A) | at least one false "winning" segment in 64% of tests; 6% after Holm correction |

## What's inside

```
src/abtest/
  srm.py          Sample ratio mismatch (chi-square), pre-period balance (SMD)
  power.py        Sample size, power and MDE for proportions and means
  frequentist.py  Two-proportion z-test, Welch t-test, confidence intervals
  bootstrap.py    Bootstrap distribution of the difference (fast exact path for 0/1 metrics)
  bayes.py        Beta-Binomial posterior, P(B > A), expected loss
  cuped.py        CUPED adjustment and comparison, simulated pre/post experiments
  sequential.py   Peeking simulation, O'Brien-Fleming and Pocock boundaries, alpha spending
  segments.py     Per-segment effects with Holm / Bonferroni / BH correction
  readout.py      One call: all of the above + a SHIP / DON'T SHIP / INVESTIGATE decision
notebooks/cookie_cats_analysis.ipynb   Full analysis with plots
streamlit_app.py                       Upload a CSV, get the readout; power calculator; peeking simulator
scripts/run_simulations.py             Reproduces every number above (~3 s)
memo.md                                Recommendation for the product team
tests/                                 22 tests, checked against statsmodels / scipy and textbook values
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

pytest -q                          # run the tests
python scripts/run_simulations.py  # reproduce the headline numbers
streamlit run streamlit_app.py     # open the app
```

Use the library directly:

```python
import pandas as pd
import abtest as ab

df = pd.read_csv("my_experiment.csv")          # columns: user_id, group, metric, [pre_metric]
r = ab.run_readout(df, pre_col="pre_metric")   # pre_col is optional; enables CUPED
print(r.decision, r.reasons, r.warnings)
print(r.srm.summary(), r.frequentist.p_value, r.bayes.prob_b_better)
```

## The app

Upload a CSV with one row per user (`user_id`, `group`, `metric`, optional `pre_metric`), or pick a built-in
dataset. You get:

- **Recommendation** (ship / don't ship / investigate) with the reasons and any warnings
  (SRM, duplicate users, missing values, pre-period imbalance)
- Lift, confidence interval, p-value, P(treatment better) and expected loss
- Bootstrap and Bayesian distributions of the difference
- CUPED variance reduction when a pre-period metric is given
- A power / sample-size calculator and an interactive peeking simulator

Decision rule: SRM at p < 0.001 → investigate. Otherwise ship only if the result is significant, in the good
direction, and P(treatment better) ≥ 95%.

**Deploy:** the app runs on Streamlit Community Cloud at
https://ab-testing-toolkit-88subarno88.streamlit.app and redeploys on every push to `main`.
To deploy your own copy, pick this repo on [share.streamlit.io](https://share.streamlit.io) with
`streamlit_app.py` as the main file. `requirements.txt` has everything the app needs.

## Methods in one line each

- **SRM:** chi-square test of group sizes vs the planned split. Strict threshold (0.001) because it runs on every test.
- **Z-test:** pooled SE for the test statistic (true under H0), unpooled SE for the confidence interval.
- **Bootstrap:** percentile interval of resampled differences. For 0/1 metrics a resampled mean is exactly
  Binomial(n, p̂)/n, so it is drawn directly.
- **Bayesian:** Beta(1, 1) prior → Beta posterior per arm; Monte Carlo for P(B > A) and expected loss.
- **CUPED:** `y − θ(x − x̄)` with θ = cov(x, y)/var(x) from pre-period data; variance shrinks by (1 − ρ²).
- **Sequential:** boundaries calibrated by Monte Carlo on the joint distribution of interim z-statistics so
  the overall false-positive rate across all looks is 5%.

## Data

`data/cookie_cats.csv`: the public Cookie Cats A/B test dataset from Kaggle (columns: `userid`, `version`,
`sum_gamerounds`, `retention_1`, `retention_7`). `data/sample_experiment.csv`: simulated experiment with a
pre-period metric (true effect +0.25, ρ = 0.7), used to demo CUPED in the app.
