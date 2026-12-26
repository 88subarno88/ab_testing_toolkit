"""Streamlit app: upload an experiment CSV and get a full A/B test readout."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import abtest as ab

st.set_page_config(page_title="A/B Test Readout", layout="wide")
C_A, C_B = "#4C72B0", "#DD8452"


@st.cache_data
def load_cookie_cats(metric: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "cookie_cats.csv")
    return pd.DataFrame({"user_id": df.userid, "group": df.version, "metric": df[metric].astype(int)})


@st.cache_data
def load_simulated() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sample_experiment.csv")


@st.cache_data(show_spinner="Running analysis...")
def cached_readout(df, group_col, metric_col, pre_col, user_col, control, treatment, alpha, higher):
    return ab.run_readout(df, group_col, metric_col, pre_col, user_col, control, treatment, alpha,
                          higher_is_better=higher)


def fmt(x: float, binary: bool) -> str:
    return f"{x:.2%}" if binary else f"{x:,.4g}"


def fmt_diff(x: float, binary: bool) -> str:
    return f"{100 * x:+.2f}pp" if binary else f"{x:+,.4g}"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Experiment data")
source = st.sidebar.radio("Data source", ["Cookie Cats: 7-day retention", "Cookie Cats: 1-day retention",
                                          "Simulated (with pre-period metric)", "Upload CSV"])
if source == "Upload CSV":
    st.sidebar.caption("One row per user. Columns: user_id, group, metric, optional pre_metric.")
    up = st.sidebar.file_uploader("CSV file", type="csv")
    if up is None:
        st.info("Upload a CSV in the sidebar, or pick one of the example datasets.")
        st.stop()
    raw = pd.read_csv(up)
elif source.startswith("Cookie Cats"):
    raw = load_cookie_cats("retention_7" if "7-day" in source else "retention_1")
else:
    raw = load_simulated()

cols = list(raw.columns)
def guess(name, default=0):
    return cols.index(name) if name in cols else default

with st.sidebar.expander("Column mapping", expanded=source == "Upload CSV"):
    user_col = st.selectbox("User id column", ["(none)"] + cols, index=guess("user_id", -1) + 1)
    group_col = st.selectbox("Group column", cols, index=guess("group"))
    metric_col = st.selectbox("Metric column", cols, index=guess("metric", min(2, len(cols) - 1)))
    pre_col = st.selectbox("Pre-period metric (for CUPED)", ["(none)"] + cols, index=guess("pre_metric", -1) + 1)

groups = sorted(raw[group_col].astype(str).unique())
if len(groups) != 2:
    st.error(f"The group column must have exactly 2 values; found {len(groups)}: {groups[:10]}")
    st.stop()
default_ctrl = next((i for i, g in enumerate(groups) if g.lower() in ("control", "a", "gate_30")), 0)
control = st.sidebar.selectbox("Control group", groups, index=default_ctrl)
treatment = [g for g in groups if g != control][0]
st.sidebar.caption(f"Treatment group: **{treatment}**")
alpha = st.sidebar.select_slider("Significance level (alpha)", [0.01, 0.05, 0.10], value=0.05)
higher = st.sidebar.radio("Which direction is good?", ["Higher is better", "Lower is better"]) == "Higher is better"

st.title("A/B Test Readout")
tab_readout, tab_power, tab_peek = st.tabs(["Readout", "Power calculator", "Peeking simulator"])

# ---------------------------------------------------------------- readout
with tab_readout:
    try:
        r = cached_readout(raw, group_col, metric_col, None if pre_col == "(none)" else pre_col,
                           None if user_col == "(none)" else user_col, control, treatment, alpha, higher)
    except Exception as e:  # show bad-input errors instead of a stack trace
        st.error(f"Could not analyse this data: {e}")
        st.stop()

    binary = r.metric_type == "binary"
    f = r.frequentist
    color = {"SHIP": "green", "DON'T SHIP": "red", "INVESTIGATE": "orange"}[r.decision]
    st.markdown(f"## Recommendation: :{color}[{r.decision}]")
    for reason in r.reasons:
        st.markdown(f"- {reason}")
    for w in r.warnings:
        st.warning(w)

    c = st.columns(5)
    c[0].metric(f"{r.control} (n={r.n_control:,})", fmt(f.mean_a, binary))
    c[1].metric(f"{r.treatment} (n={r.n_treatment:,})", fmt(f.mean_b, binary),
                fmt_diff(f.diff, binary), delta_color="normal" if higher else "inverse")
    c[2].metric("Relative lift", f"{f.rel_lift:+.2%}")
    c[3].metric("p-value", f"{f.p_value:.4f}")
    p_better = r.bayes.prob_b_better
    c[4].metric(f"P({r.treatment} better)", f"{p_better if higher else 1 - p_better:.1%}")

    st.subheader("1. Sanity checks")
    s1, s2 = st.columns(2)
    with s1:
        (st.error if r.srm.mismatch else st.success)(f"Sample ratio: {r.srm.summary()}")
    with s2:
        if r.balance is not None:
            st.dataframe(r.balance.round(4), hide_index=True)
        else:
            st.caption("No pre-period metric given, so no pre-period balance check.")

    st.subheader("2. Three analyses of the same test")
    label = "Frequentist (CUPED-adjusted)" if r.cuped else (
        "Frequentist (z-test)" if binary else "Frequentist (Welch t-test)")
    table = pd.DataFrame([
        {"method": label, "estimate of diff": f.diff, "interval low": f.ci_low, "interval high": f.ci_high,
         "p-value / P(better)": f"p = {f.p_value:.4f}"},
        {"method": "Bootstrap (raw metric)", "estimate of diff": r.bootstrap.observed_diff,
         "interval low": r.bootstrap.ci_low, "interval high": r.bootstrap.ci_high,
         "p-value / P(better)": f"p = {r.bootstrap.p_value:.4f}"},
        {"method": "Bayesian", "estimate of diff": float(np.mean(r.bayes.diff_samples)),
         "interval low": r.bayes.lift_ci_low, "interval high": r.bayes.lift_ci_high,
         "p-value / P(better)": f"P(B>A) = {r.bayes.prob_b_better:.1%}"},
    ])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.5f")
                                for k in ["estimate of diff", "interval low", "interval high"]})
    st.caption(f"Expected loss if you ship {r.treatment}: {r.bayes.expected_loss_b:.5f}; "
               f"if you keep {r.control}: {r.bayes.expected_loss_a:.5f} (metric units, higher-is-better view).")

    g1, g2 = st.columns(2)
    with g1:
        fig = go.Figure()
        fig.add_histogram(x=r.bootstrap.diffs, nbinsx=60, name="bootstrap", marker_color=C_B, opacity=0.6,
                          histnorm="probability density")
        fig.add_histogram(x=r.bayes.diff_samples[:50_000], nbinsx=60, name="Bayesian posterior",
                          marker_color=C_A, opacity=0.5, histnorm="probability density")
        fig.add_vline(0, line_dash="dash", line_color="grey")
        fig.update_layout(barmode="overlay", title=f"Distribution of {r.treatment} − {r.control}",
                          height=350, margin=dict(t=50, b=30))
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = go.Figure()
        names = [label, "Bootstrap", "Bayesian"]
        est = table["estimate of diff"]; lo = table["interval low"]; hi = table["interval high"]
        fig.add_trace(go.Scatter(x=est, y=names, mode="markers", marker=dict(size=10, color=C_B),
                                 error_x=dict(type="data", symmetric=False, array=hi - est, arrayminus=est - lo)))
        fig.add_vline(0, line_dash="dash", line_color="grey")
        fig.update_layout(title=f"{int((1 - alpha) * 100)}% intervals for the difference", height=350,
                          margin=dict(t=50, b=30), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    if r.cuped:
        st.subheader("3. CUPED variance reduction")
        cu = r.cuped
        k = st.columns(4)
        k[0].metric("corr(pre, metric)", f"{cu.rho:.2f}")
        k[1].metric("Variance reduction", f"{cu.variance_reduction:.1%}")
        k[2].metric("CI width shrinks by", f"{cu.ci_shrinkage:.1%}")
        k[3].metric("Users saved for same power", f"{cu.sample_size_saving:.1%}")
        st.caption(f"Raw: diff {cu.raw.diff:+.4g}, CI [{cu.raw.ci_low:+.4g}, {cu.raw.ci_high:+.4g}], p = {cu.raw.p_value:.4f}. "
                   f"CUPED: diff {cu.adjusted.diff:+.4g}, CI [{cu.adjusted.ci_low:+.4g}, {cu.adjusted.ci_high:+.4g}], "
                   f"p = {cu.adjusted.p_value:.4g}.")
    if r.mde_abs is not None:
        st.caption(f"Power note: with {min(r.n_control, r.n_treatment):,} users per group this test could detect "
                   f"an absolute change of about ±{r.mde_abs:.4f} with 80% power.")

# ---------------------------------------------------------------- power calculator
with tab_power:
    st.subheader("How many users do I need?")
    p1, p2 = st.columns(2)
    with p1:
        base = st.number_input("Baseline conversion rate", 0.001, 0.999, 0.19, 0.01, format="%.3f")
        mde_type = st.radio("MDE type", ["Relative", "Absolute"], horizontal=True)
        mde = st.number_input("Minimum detectable effect " + ("(e.g. 0.05 = +5%)" if mde_type == "Relative" else "(e.g. 0.01 = +1pp)"),
                              0.0005, 1.0, 0.05 if mde_type == "Relative" else 0.01, 0.005, format="%.4f")
        a_ = st.select_slider("alpha", [0.01, 0.05, 0.10], value=0.05, key="pa")
        pw = st.select_slider("power", [0.7, 0.8, 0.9, 0.95], value=0.8)
        daily = st.number_input("Eligible users per day (both groups)", 1, 10_000_000, 5_000, 500)
    with p2:
        try:
            n = ab.sample_size_proportions(base, mde, a_, pw, relative=mde_type == "Relative")
            st.metric("Users per group", f"{n:,}")
            st.metric("Total users", f"{2 * n:,}")
            st.metric("Days to run", f"{int(np.ceil(2 * n / daily)):,}")
            grid = np.linspace(mde * 0.3, mde * 2, 40)
            ns = [ab.sample_size_proportions(base, m, a_, pw, relative=mde_type == "Relative") for m in grid]
            fig = go.Figure(go.Scatter(x=grid, y=ns, mode="lines", line_color=C_B))
            fig.update_layout(xaxis_title="MDE", yaxis_title="users per group", yaxis_type="log",
                              title="Smaller effects need many more users (n ∝ 1/MDE²)", height=320)
            st.plotly_chart(fig, width="stretch")
        except ValueError as e:
            st.error(str(e))

# ---------------------------------------------------------------- peeking simulator
with tab_peek:
    st.subheader("What happens if you check results every day?")
    st.write("Simulates A/A tests (no real difference) and checks the z-test after every day.")
    q1, q2, q3 = st.columns(3)
    sims = q1.select_slider("Simulated A/A tests", [200, 500, 1000, 2000], value=1000)
    looks = q2.slider("Days (looks)", 2, 30, 20)
    upl = q3.select_slider("New users per group per day", [100, 250, 500, 1000], value=500)
    if st.button("Run simulation", type="primary"):
        res = ab.simulate_peeking(sims, looks, upl, 0.2)
        m = st.columns(4)
        m[0].metric("Test once at the end", f"{res.fpr_fixed_horizon:.1%}")
        m[1].metric("Peek daily, stop at p<0.05", f"{res.fpr_peeking:.1%}")
        m[2].metric("O'Brien-Fleming", f"{res.fpr_obf:.1%}")
        m[3].metric("Pocock", f"{res.fpr_pocock:.1%}")
        days = np.arange(1, looks + 1)
        fig = go.Figure()
        fig.add_scatter(x=days, y=100 * res.fpr_by_look, mode="lines+markers", name="peeking", line_color=C_B)
        fig.add_hline(5, line_dash="dash", annotation_text="nominal 5%")
        fig.update_layout(xaxis_title="days checked", yaxis_title="false-positive rate (%)", height=320)
        st.plotly_chart(fig, width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=days, y=res.boundaries_obf, name="O'Brien-Fleming")
        fig.add_scatter(x=days, y=res.boundaries_pocock, name="Pocock")
        fig.add_hline(1.96, line_dash="dash", annotation_text="naive 1.96")
        fig.update_layout(xaxis_title="look", yaxis_title="critical |z|", yaxis_range=[0, 6], height=320,
                          title="Sequential boundaries that keep the overall false-positive rate at 5%")
        st.plotly_chart(fig, width="stretch")
