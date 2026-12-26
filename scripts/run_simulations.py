"""Reproduce the headline numbers: Cookie Cats readout, CUPED saving, peeking false-positive rate.

Usage: python scripts/run_simulations.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

import abtest as ab


def cookie_cats():
    df = pd.read_csv(ROOT / "data" / "cookie_cats.csv")
    print("== Cookie Cats ==")
    print(ab.srm_check(df.version.value_counts().to_dict()).summary())
    for m in ["retention_1", "retention_7"]:
        d = pd.DataFrame({"user_id": df.userid, "group": df.version, "metric": df[m].astype(int)})
        r = ab.run_readout(d)
        f = r.frequentist
        print(f"{m}: {f.mean_a:.2%} -> {f.mean_b:.2%} ({100 * f.diff:+.2f}pp, {f.rel_lift:+.1%}), "
              f"95% CI [{100 * f.ci_low:+.2f}, {100 * f.ci_high:+.2f}]pp, p = {f.p_value:.4f}, "
              f"P(gate_40 better) = {r.bayes.prob_b_better:.1%} -> {r.decision}")


def cuped(n_sims=1_000, rho=0.7):
    raw, adj = [], []
    for s in range(n_sims):
        d = ab.simulate_pre_post(2_000, effect=0.20, rho=rho, seed=100 + s)
        a, b = d[d.group == "control"], d[d.group == "treatment"]
        c = ab.cuped_compare(a.metric, a.pre_metric, b.metric, b.pre_metric)
        raw.append(c.raw.diff)
        adj.append(c.adjusted.diff)
    raw, adj = np.array(raw), np.array(adj)
    vr = 1 - adj.var() / raw.var()
    print(f"\n== CUPED ({n_sims} sims, rho={rho}) ==")
    print(f"mean estimate raw {raw.mean():.3f} / CUPED {adj.mean():.3f} (truth 0.200)")
    print(f"variance reduction {vr:.1%} -> about {vr:.0%} fewer users for the same power")


def peeking():
    r = ab.simulate_peeking(n_sims=1_000, n_looks=20, users_per_look=500, p=0.20, seed=0)
    print("\n== Peeking (1,000 A/A tests, 20 daily looks) ==")
    print(f"fixed horizon {r.fpr_fixed_horizon:.1%} | daily peeking {r.fpr_peeking:.1%} | "
          f"O'Brien-Fleming {r.fpr_obf:.1%} | Pocock {r.fpr_pocock:.1%}")


if __name__ == "__main__":
    cookie_cats()
    cuped()
    peeking()
