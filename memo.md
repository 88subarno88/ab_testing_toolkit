# Memo: Should we move the first gate from level 30 to level 40?

**To:** Cookie Cats product team
**Re:** A/B test `gate_30` (control) vs `gate_40` (treatment), 90,189 new players

## Recommendation

**No. Keep the first gate at level 30.** Moving it to level 40 lowered 7-day retention by 0.8 percentage
points (−4.3% relative), and we are confident the drop is real.

## What we found

| Metric | gate_30 | gate_40 | Difference | 95% CI | p-value | P(gate_40 better) |
|---|---|---|---|---|---|---|
| 1-day retention | 44.82% | 44.23% | −0.59pp (−1.3%) | −1.24 to +0.06pp | 0.074 | 3.7% |
| **7-day retention** | **19.02%** | **18.20%** | **−0.82pp (−4.3%)** | **−1.33 to −0.31pp** | **0.0016** | **0.1%** |

- **7-day retention is the primary metric.** It is closer to long-term value (revenue, lifetime) than day-1
  retention, and the gate exists to shape the longer play pattern.
- Three independent methods (z-test, bootstrap, Bayesian) give the same answer. The Bayesian view says there
  is a 99.9% chance gate_40 is worse, and shipping it would cost an expected 0.82pp of 7-day retention.
- **Not a novelty effect.** A novelty effect fades over time; this one grows from day 1 (−1.3%) to day 7 (−4.3%).
  A likely reason: an earlier forced break stops players from burning out, so more of them come back.
- **Where the loss happens.** The drop is concentrated in players with 31-100 rounds (−2.2pp, significant after
  Holm correction), the group that actually reaches levels 30-40. Treat this as descriptive only: rounds played are
  measured after assignment, so this split is not a clean causal segment.

## Can we trust it?

- **Randomization:** 44,700 vs 45,489 players. The sample-ratio check gives p = 0.009: it passes the standard
  0.001 threshold, but is borderline. Recommend a quick look at assignment logging; it does not change the decision,
  because the effect is consistent across methods.
- **Power:** with ~45k players per group the test could detect changes of ±0.74pp in 7-day retention, so it was
  sized well for this question.
- **No peeking issue:** this is a single, fixed-horizon analysis.

## If we test gates again

1. Pre-register 7-day retention as the primary metric, with day-1 retention and revenue as guardrails.
2. Size the test with the power calculator in the app (≈25k players per group for a 1pp change).
3. If you want to monitor results daily, use the O'Brien-Fleming sequential boundaries in the toolkit. Checking a
   plain p-value every day pushed the false-positive rate from 5% to 25% in our simulation.
4. For returning-player experiments, add a pre-period metric and use CUPED: with a correlation of 0.7 it needs about
   half the users.
