"""
Portfolio Risk Analytics — Streamlit Dashboard
===============================================
Quantitative finance analytics platform:
  - Efficient Frontier (Markowitz MPT)
  - Monte Carlo multi-asset simulation
  - VaR/CVaR risk measurement (3 methodologies)
  - Momentum strategy backtest with transaction costs
  - Correlation regime analysis (calm vs. crisis)
  - Factor exposure analysis

Author: Shelby Bearden | Shook Capital Analytics
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Risk Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    .stSidebar { background-color: #161b22; }
    div[data-testid="metric-container"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
    }
    h1, h2, h3 { color: #e6edf3; }
    .insight-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-left: 4px solid #58a6ff;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
    }
    .risk-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-left: 4px solid #f85149;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

PLOTLY_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font=dict(color="#e6edf3", family="Inter, sans-serif"),
)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_or_generate_data():
    from src.portfolio_data import generate_price_history, compute_returns, save_data
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    prices_path = os.path.join(data_dir, "prices.csv")

    if os.path.exists(prices_path):
        prices  = pd.read_csv(prices_path, index_col=0, parse_dates=True)
        returns = pd.read_csv(os.path.join(data_dir, "returns.csv"), index_col=0, parse_dates=True)
        regime  = pd.read_csv(os.path.join(data_dir, "regimes.csv"), index_col=0, squeeze=True if hasattr(pd.DataFrame, 'squeeze') else False)
        if hasattr(regime, 'iloc'):
            regime = regime.iloc[:, 0] if regime.ndim > 1 else regime
    else:
        prices, regime = generate_price_history(n_years=5)
        returns = compute_returns(prices)
        save_data(prices, returns, regime, data_dir)

    return prices, returns, regime


@st.cache_data
def run_all_models(prices_hash):
    from src.risk_models import (
        compute_efficient_frontier, monte_carlo_portfolio,
        compute_var_cvar, backtest_momentum_strategy,
        correlation_regime_analysis, factor_exposure_analysis,
    )
    prices, returns, regime = load_or_generate_data()

    ef     = compute_efficient_frontier(returns)
    max_sharpe_weights = ef["max_sharpe"]["weights"]

    mc     = monte_carlo_portfolio(returns, max_sharpe_weights, n_simulations=500, n_days=252)
    var    = compute_var_cvar(returns, max_sharpe_weights)
    bt     = backtest_momentum_strategy(prices, lookback=60, rebalance_freq=20, top_n=3)
    reg    = correlation_regime_analysis(returns, regime)
    factor = factor_exposure_analysis(returns, max_sharpe_weights)

    return ef, mc, var, bt, reg, factor, returns, regime


# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Loading market data and running risk models..."):
    prices, returns, regime = load_or_generate_data()
    ef, mc, var, bt, reg, factor, returns_df, regime_series = run_all_models(len(prices))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Portfolio Risk Analytics")
    st.markdown("*Shook Capital Quant Finance*")
    st.markdown("---")
    st.markdown("**Universe:** 10 Assets (Equity, Fixed Income, Commodity, FX)")
    st.markdown("**History:** 5 Years (simulated with regime switching)")
    st.markdown("**MC Simulations:** 500 paths × 252 days")
    st.markdown("---")
    portfolio_value = st.number_input("Portfolio Value ($)", value=1_000_000, step=100_000, format="%d")
    st.markdown("---")
    st.caption("Built by Shelby Bearden")
    st.caption("github.com/Fueldesk")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 📈 Portfolio Risk Analytics")
st.markdown("*Quantitative finance risk platform — Markowitz, Monte Carlo, VaR/CVaR, Backtesting*")
st.markdown("---")

# ── Top KPIs ──────────────────────────────────────────────────────────────────
ms = ef["max_sharpe"]
mv = ef["min_variance"]

c1, c2, c3, c4, c5 = st.columns(5)
with c1: st.metric("Max Sharpe Portfolio", f"{ms['return']:.1%} return")
with c2: st.metric("Max Sharpe Vol", f"{ms['vol']:.1%}")
with c3: st.metric("Sharpe Ratio", f"{ms['sharpe']:.2f}")
with c4: st.metric("MC Expected (1Y)", f"${mc['expected_final']:,.0f}")
with c5: st.metric("Prob of Profit (1Y)", f"{mc['prob_profit']:.0%}")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🎯 Efficient Frontier",
    "🎲 Monte Carlo",
    "⚠️ VaR / CVaR",
    "📊 Backtesting",
    "🔗 Correlation Regimes",
    "🧮 Factor Exposure",
])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1: EFFICIENT FRONTIER
# ──────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown("## Markowitz Efficient Frontier")
    st.markdown("""
    <div class="insight-box">
    <b>Modern Portfolio Theory:</b> For any given level of risk (volatility), there exists an optimal
    portfolio that maximizes expected return. The curve connecting these optima is the Efficient Frontier.
    Any portfolio below the frontier is suboptimal — it bears too much risk for its return.
    We use quadratic programming to solve for the exact optima.
    </div>
    """, unsafe_allow_html=True)

    sim = ef["simulated"]
    frontier = ef["frontier"]

    fig = go.Figure()

    # Simulated portfolios (colored by Sharpe ratio)
    fig.add_trace(go.Scatter(
        x=sim["volatility"] * 100, y=sim["return"] * 100,
        mode="markers",
        marker=dict(
            size=4, color=sim["sharpe"],
            colorscale="RdYlGn", colorbar=dict(title="Sharpe Ratio"),
            opacity=0.6, showscale=True,
        ),
        name="Simulated Portfolios",
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<br>Sharpe: %{marker.color:.2f}",
    ))

    # Efficient Frontier line
    fig.add_trace(go.Scatter(
        x=frontier["frontier_vol"] * 100, y=frontier["target_return"] * 100,
        mode="lines", name="Efficient Frontier",
        line=dict(color="#58a6ff", width=3),
    ))

    # Max Sharpe
    fig.add_trace(go.Scatter(
        x=[ms["vol"] * 100], y=[ms["return"] * 100],
        mode="markers+text",
        marker=dict(size=16, color="#3fb950", symbol="star"),
        text=["⭐ Max Sharpe"], textposition="top center",
        name="Max Sharpe",
    ))

    # Min Variance
    fig.add_trace(go.Scatter(
        x=[mv["vol"] * 100], y=[mv["return"] * 100],
        mode="markers+text",
        marker=dict(size=16, color="#ffa657", symbol="diamond"),
        text=["◆ Min Vol"], textposition="top center",
        name="Min Variance",
    ))

    fig.update_layout(
        title="Efficient Frontier — 10-Asset Portfolio Optimization",
        xaxis_title="Annual Volatility (%)",
        yaxis_title="Expected Annual Return (%)",
        **PLOTLY_DARK, height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Portfolio weights
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Max Sharpe Portfolio Weights")
        w_df = pd.DataFrame([
            {"Asset": k, "Weight": v} for k, v in ms["weights"].items() if v > 0.001
        ]).sort_values("Weight", ascending=True)
        fig2 = px.bar(w_df, x="Weight", y="Asset", orientation="h",
                      color="Weight", color_continuous_scale="Blues",
                      labels={"Weight": "Allocation %", "Asset": ""},
                      text=[f"{v:.1%}" for v in w_df["Weight"]])
        fig2.update_layout(**PLOTLY_DARK, height=350, coloraxis_showscale=False)
        fig2.update_traces(textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown("### Min Variance Portfolio Weights")
        w_df2 = pd.DataFrame([
            {"Asset": k, "Weight": v} for k, v in mv["weights"].items() if v > 0.001
        ]).sort_values("Weight", ascending=True)
        fig3 = px.bar(w_df2, x="Weight", y="Asset", orientation="h",
                      color="Weight", color_continuous_scale="Oranges",
                      labels={"Weight": "Allocation %", "Asset": ""},
                      text=[f"{v:.1%}" for v in w_df2["Weight"]])
        fig3.update_layout(**PLOTLY_DARK, height=350, coloraxis_showscale=False)
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2: MONTE CARLO
# ──────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown("## Monte Carlo Simulation — 1-Year Portfolio Projection")
    st.markdown("""
    <div class="insight-box">
    <b>Why Multi-Asset Monte Carlo:</b> Unlike single-asset MC, this simulation uses Cholesky
    decomposition to generate properly correlated asset returns. Correlation structure matters —
    in a portfolio, the correlation between bonds and equities determines how well the portfolio
    hedges during equity drawdowns. Ignoring it overstates diversification benefit.
    </div>
    """, unsafe_allow_html=True)

    # Scale by portfolio value
    scaling = portfolio_value / mc["initial_value"]
    final_vals = mc["final_values"] * scaling
    paths_sample = mc["paths"][:100] * scaling  # Show 100 paths for clarity

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Expected End Value", f"${mc['expected_final']*scaling:,.0f}")
    with c2: st.metric("P5 Scenario", f"${mc['percentiles']['p5']*scaling:,.0f}")
    with c3: st.metric("P95 Scenario", f"${mc['percentiles']['p95']*scaling:,.0f}")
    with c4: st.metric("Prob Loss > 20%", f"{mc['prob_loss_20pct']:.1%}")

    fig = go.Figure()

    # Simulation paths (faint)
    for i in range(min(100, len(paths_sample))):
        fig.add_trace(go.Scatter(
            x=list(range(mc["n_days"] + 1)),
            y=paths_sample[i],
            mode="lines",
            line=dict(width=0.5, color="rgba(88,166,255,0.1)"),
            showlegend=False,
        ))

    # Percentile bands
    p5  = np.percentile(mc["paths"] * scaling, 5, axis=0)
    p25 = np.percentile(mc["paths"] * scaling, 25, axis=0)
    p50 = np.percentile(mc["paths"] * scaling, 50, axis=0)
    p75 = np.percentile(mc["paths"] * scaling, 75, axis=0)
    p95 = np.percentile(mc["paths"] * scaling, 95, axis=0)
    days = list(range(mc["n_days"] + 1))

    fig.add_trace(go.Scatter(x=days, y=p95, mode="lines",
                              line=dict(color="#3fb950", dash="dash"), name="P95"))
    fig.add_trace(go.Scatter(x=days, y=p75, mode="lines",
                              line=dict(color="#3fb950", width=1), name="P75"))
    fig.add_trace(go.Scatter(x=days, y=p50, mode="lines",
                              line=dict(color="#58a6ff", width=2.5), name="Median"))
    fig.add_trace(go.Scatter(x=days, y=p25, mode="lines",
                              line=dict(color="#ffa657", width=1), name="P25"))
    fig.add_trace(go.Scatter(x=days, y=p5, mode="lines",
                              line=dict(color="#f85149", dash="dash"), name="P5"))

    fig.add_hline(y=portfolio_value, line_dash="dot", line_color="#e6edf3",
                  annotation_text="Initial Value")

    fig.update_layout(
        title=f"Monte Carlo Simulation — {mc['n_simulations']:,} Paths × 252 Days",
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value ($)",
        **PLOTLY_DARK, height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Final value distribution
    fig_hist = px.histogram(
        final_vals, nbins=60, title="Distribution of 1-Year Ending Portfolio Values",
        labels={"value": "Portfolio Value ($)", "count": "Frequency"},
        color_discrete_sequence=["#58a6ff"],
    )
    fig_hist.add_vline(x=portfolio_value, line_dash="dash", line_color="#e6edf3",
                        annotation_text="Initial Value")
    fig_hist.add_vline(x=mc["percentiles"]["p5"] * scaling, line_dash="dash",
                        line_color="#f85149", annotation_text="P5")
    fig_hist.update_layout(**PLOTLY_DARK, height=320)
    st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3: VaR / CVaR
# ──────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown("## Value at Risk (VaR) & Conditional VaR (CVaR)")
    st.markdown("""
    <div class="risk-box">
    <b>Three Methodologies Compared:</b><br>
    <b>Historical:</b> Non-parametric — uses actual return distribution. Captures fat tails but
    limited by history. Best for stable markets.<br>
    <b>Parametric:</b> Assumes Gaussian distribution. Fast and intuitive but underestimates
    tail risk in practice (markets have fat tails).<br>
    <b>Monte Carlo:</b> Forward-looking, incorporates correlation structure. Most flexible but
    computationally expensive. Industry standard for derivatives desks.
    </div>
    """, unsafe_allow_html=True)

    var_data = var["results"]
    scale = portfolio_value / var["portfolio_value"]

    rows = []
    for cl, d in var_data.items():
        rows.append({
            "Confidence": cl,
            "Hist VaR ($)":  f"${d['hist_var_dollar']*scale:,.0f}",
            "Hist CVaR ($)": f"${d['hist_cvar_dollar']*scale:,.0f}",
            "Para VaR ($)":  f"${d['para_var_dollar']*scale:,.0f}",
            "Para CVaR ($)": f"${d['para_cvar_dollar']*scale:,.0f}",
            "MC VaR ($)":    f"${d['mc_var_dollar']*scale:,.0f}",
            "MC CVaR ($)":   f"${d['mc_cvar_dollar']*scale:,.0f}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # Visual comparison
    cl_labels = list(var_data.keys())
    fig = make_subplots(rows=1, cols=3,
                         subplot_titles=["Historical", "Parametric", "Monte Carlo"])

    for col_idx, method_prefix in enumerate(["hist", "para", "mc"], 1):
        var_vals  = [var_data[cl][f"{method_prefix}_var_dollar"]  * scale for cl in cl_labels]
        cvar_vals = [var_data[cl][f"{method_prefix}_cvar_dollar"] * scale for cl in cl_labels]

        fig.add_trace(go.Bar(x=cl_labels, y=var_vals,  name="VaR",
                              marker_color="#ffa657", showlegend=(col_idx==1)),
                      row=1, col=col_idx)
        fig.add_trace(go.Bar(x=cl_labels, y=cvar_vals, name="CVaR",
                              marker_color="#f85149", showlegend=(col_idx==1)),
                      row=1, col=col_idx)

    fig.update_layout(
        title="VaR vs CVaR by Methodology and Confidence Level",
        **PLOTLY_DARK, height=380, barmode="group",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <div class="insight-box">
    <b>Key Insight:</b> CVaR (Expected Shortfall) is always larger than VaR — it answers
    "given that we breach VaR, how bad is the average loss?" CVaR is the preferred risk measure
    under Basel III/IV because it better captures tail risk. For a ${portfolio_value:,.0f} portfolio,
    the 95% 1-day CVaR measures the expected loss on the worst 5% of trading days.
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4: BACKTESTING
# ──────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown("## Momentum Strategy Backtest")
    st.markdown("""
    <div class="insight-box">
    <b>Transaction Cost Modeling:</b> Most backtests overestimate returns by ignoring trading costs.
    This backtest applies {:.0f} basis points per round-trip trade — reflecting realistic bid-ask
    spread and market impact for institutional-size trades. Turnover is tracked on every rebalance.
    </div>
    """.format(bt["transaction_costs_bps"]), unsafe_allow_html=True)

    strat  = bt["metrics"]["strategy"]
    bmark  = bt["metrics"]["benchmark"]

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Strategy CAGR",  f"{strat['cagr']:.1%}",
                        delta=f"{strat['cagr']-bmark['cagr']:+.1%} vs benchmark")
    with c2: st.metric("Strategy Sharpe", f"{strat['sharpe']:.2f}",
                        delta=f"{strat['sharpe']-bmark['sharpe']:+.2f}")
    with c3: st.metric("Max Drawdown",   f"{strat['max_drawdown']:.1%}")
    with c4: st.metric("Avg Turnover",   f"{bt['avg_turnover']:.0%}/rebalance")

    fig = go.Figure()
    scale_strat = portfolio_value / bt["portfolio_values"].iloc[0]
    scale_bmark = portfolio_value / bt["benchmark_values"].iloc[0]

    fig.add_trace(go.Scatter(
        x=bt["portfolio_values"].index, y=bt["portfolio_values"] * scale_strat,
        name="Momentum Strategy", line=dict(color="#3fb950", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=bt["benchmark_values"].index, y=bt["benchmark_values"] * scale_bmark,
        name="Equal-Weight Benchmark", line=dict(color="#8b949e", width=2, dash="dash"),
    ))
    fig.update_layout(
        title="Strategy vs. Benchmark — 5-Year Backtest",
        yaxis_title="Portfolio Value ($)",
        **PLOTLY_DARK, height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Performance table
    perf_data = {
        "Metric": ["CAGR", "Volatility", "Sharpe Ratio", "Max Drawdown", "Total Return", "Final Value"],
        "Strategy": [
            f"{strat['cagr']:.2%}", f"{strat['volatility']:.2%}",
            f"{strat['sharpe']:.2f}", f"{strat['max_drawdown']:.2%}",
            f"{strat['total_return']:.2%}", f"${strat['final_value']*scale_strat:,.0f}",
        ],
        "Benchmark": [
            f"{bmark['cagr']:.2%}", f"{bmark['volatility']:.2%}",
            f"{bmark['sharpe']:.2f}", f"{bmark['max_drawdown']:.2%}",
            f"{bmark['total_return']:.2%}", f"${bmark['final_value']*scale_bmark:,.0f}",
        ],
    }
    st.dataframe(pd.DataFrame(perf_data), hide_index=True, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 5: CORRELATION REGIMES
# ──────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown("## Correlation Regime Analysis")
    st.markdown("""
    <div class="risk-box">
    <b>Diversification Myth:</b> Portfolio theory assumes stable correlations. In practice,
    correlations surge during market stress — precisely when diversification is most needed.
    This analysis quantifies how much correlation structure shifts between calm and crisis regimes.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Avg Calm Correlation",   f"{reg['avg_calm']:.3f}")
    with c2: st.metric("Avg Crisis Correlation",  f"{reg['avg_crisis']:.3f}")
    with c3: st.metric("Correlation Spike",       f"+{reg['corr_increase']:.3f}",
                        delta=f"{reg['corr_increase']/reg['avg_calm']:.0%} increase",
                        delta_color="inverse")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.imshow(reg["calm_corr"].round(2),
                         title="Calm Market Correlations",
                         color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         text_auto=True, aspect="auto")
        fig.update_layout(**PLOTLY_DARK, height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.imshow(reg["crisis_corr"].round(2),
                         title="Crisis Market Correlations",
                         color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         text_auto=True, aspect="auto")
        fig.update_layout(**PLOTLY_DARK, height=420)
        st.plotly_chart(fig, use_container_width=True)

    # Delta heatmap
    fig_delta = px.imshow(reg["delta_corr"].round(3),
                           title="Correlation Change: Crisis - Calm (Higher = More Correlated in Crisis)",
                           color_continuous_scale="Reds", aspect="auto", text_auto=True)
    fig_delta.update_layout(**PLOTLY_DARK, height=420)
    st.plotly_chart(fig_delta, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 6: FACTOR EXPOSURE
# ──────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown("## Factor Exposure Analysis")

    exp = factor["exposures"]
    exp_df = pd.DataFrame([
        {
            "Asset": ticker,
            "Beta to Portfolio": data["beta_to_portfolio"],
            "R-Squared": data["r_squared"],
            "Weight": data["weight"],
            "Significant": "Yes" if data["p_value"] < 0.05 else "No",
        }
        for ticker, data in exp.items()
    ]).sort_values("Beta to Portfolio", ascending=False)

    fig = px.scatter(
        exp_df, x="R-Squared", y="Beta to Portfolio",
        size="Weight", color="Beta to Portfolio",
        color_continuous_scale="RdYlGn",
        hover_name="Asset", text="Asset",
        title="Factor Exposure: Beta vs. Explanatory Power",
        labels={"R-Squared": "R² (Explanatory Power)", "Beta to Portfolio": "Portfolio Beta"},
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(**PLOTLY_DARK, height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(exp_df, hide_index=True, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    <b>Interpretation:</b> Higher beta assets amplify portfolio moves. R² indicates how
    much of an asset's return variance is explained by portfolio movements. Assets with
    high R² and low weight may be candidates for increased allocation if their expected
    return justifies the exposure.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.caption("Portfolio Risk Analytics | Built by Shelby Bearden | Shook Capital Analytics | github.com/Fueldesk/portfolio-risk-analytics")
