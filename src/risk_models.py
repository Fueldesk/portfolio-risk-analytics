"""
Portfolio Risk Analytics — Core Risk Models
============================================
Implements:
  1. Markowitz Mean-Variance Optimization (Efficient Frontier)
  2. Monte Carlo simulation for multi-asset scenario modeling
  3. VaR and CVaR at portfolio level (Historical + Parametric + MC)
  4. Historical backtesting framework with transaction cost modeling
  5. Correlation regime analysis (calm vs. crisis)
  6. Factor exposure analysis
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


# ── 1. Efficient Frontier ──────────────────────────────────────────────────────

def compute_efficient_frontier(
    returns: pd.DataFrame,
    n_portfolios: int = 5000,
    risk_free_rate: float = 0.045,
) -> dict:
    """
    Markowitz Mean-Variance Optimization.
    Generates random portfolios + traces the efficient frontier using
    sequential quadratic programming (SQP) via scipy.optimize.

    Returns:
        - Simulated portfolios (annualized return, volatility, Sharpe)
        - Optimal portfolios: max Sharpe, min variance, max return
        - Frontier: volatility → return tradeoff curve
    """
    mu     = returns.mean() * 252        # Annualized expected returns
    sigma  = returns.cov() * 252         # Annualized covariance matrix
    n      = len(mu)
    tickers = list(returns.columns)

    # ── Random portfolio simulation ────────────────────────────────────────────
    sim_weights = np.random.dirichlet(np.ones(n), size=n_portfolios)
    sim_returns = sim_weights @ mu.values
    sim_vols    = np.sqrt(np.einsum("ij,jk,ik->i", sim_weights, sigma.values, sim_weights))
    sim_sharpes = (sim_returns - risk_free_rate) / sim_vols

    sim_df = pd.DataFrame({
        "return":    sim_returns,
        "volatility": sim_vols,
        "sharpe":    sim_sharpes,
    })

    # ── Optimized portfolios ───────────────────────────────────────────────────
    def portfolio_stats(w):
        ret = w @ mu.values
        vol = np.sqrt(w @ sigma.values @ w)
        shr = (ret - risk_free_rate) / vol
        return ret, vol, shr

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds      = tuple((0, 1) for _ in range(n))
    w0          = np.ones(n) / n  # Equal weight starting point

    # Max Sharpe
    result_sharpe = minimize(
        lambda w: -portfolio_stats(w)[2],
        w0, method="SLSQP", bounds=bounds, constraints=constraints,
    )
    w_sharpe = result_sharpe.x if result_sharpe.success else w0
    r_sharpe, v_sharpe, s_sharpe = portfolio_stats(w_sharpe)

    # Min Variance
    result_minvar = minimize(
        lambda w: portfolio_stats(w)[1],
        w0, method="SLSQP", bounds=bounds, constraints=constraints,
    )
    w_minvar = result_minvar.x if result_minvar.success else w0
    r_minvar, v_minvar, s_minvar = portfolio_stats(w_minvar)

    # ── Efficient Frontier trace ───────────────────────────────────────────────
    target_returns = np.linspace(r_minvar, mu.max(), 60)
    frontier_vols  = []
    for target in target_returns:
        con = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: w @ mu.values - t},
        ]
        res = minimize(
            lambda w: portfolio_stats(w)[1],
            w0, method="SLSQP", bounds=bounds, constraints=con,
        )
        frontier_vols.append(res.fun if res.success else np.nan)

    frontier_df = pd.DataFrame({
        "target_return": target_returns,
        "frontier_vol":  frontier_vols,
    }).dropna()

    return {
        "simulated":      sim_df,
        "max_sharpe":     {"weights": dict(zip(tickers, w_sharpe)), "return": r_sharpe, "vol": v_sharpe, "sharpe": s_sharpe},
        "min_variance":   {"weights": dict(zip(tickers, w_minvar)), "return": r_minvar, "vol": v_minvar, "sharpe": s_minvar},
        "frontier":       frontier_df,
        "tickers":        tickers,
        "annual_returns": mu.to_dict(),
        "annual_vols":    (returns.std() * np.sqrt(252)).to_dict(),
    }


# ── 2. Monte Carlo Simulation ──────────────────────────────────────────────────

def monte_carlo_portfolio(
    returns: pd.DataFrame,
    weights: dict,
    initial_value: float = 1_000_000,
    n_simulations: int = 1000,
    n_days: int = 252,
) -> dict:
    """
    Monte Carlo simulation using Geometric Brownian Motion with
    Cholesky-correlated asset returns. More sophisticated than single-asset MC
    because it properly accounts for cross-asset correlations.

    Args:
        weights: dict of {ticker: weight}
        initial_value: portfolio value in dollars
    """
    tickers = list(weights.keys())
    w       = np.array([weights[t] for t in tickers])
    ret_sub = returns[tickers]

    mu_daily    = ret_sub.mean().values
    cov_daily   = ret_sub.cov().values
    L           = np.linalg.cholesky(np.nan_to_num(cov_daily) + 1e-8 * np.eye(len(tickers)))

    all_paths = np.zeros((n_simulations, n_days + 1))
    all_paths[:, 0] = initial_value

    for s in range(n_simulations):
        portfolio_val = initial_value
        for t in range(n_days):
            z = np.random.standard_normal(len(tickers))
            corr_z = L @ z
            asset_returns = mu_daily + corr_z
            portfolio_return = w @ asset_returns
            portfolio_val *= (1 + portfolio_return)
            all_paths[s, t + 1] = portfolio_val

    final_vals = all_paths[:, -1]
    total_returns = (final_vals - initial_value) / initial_value

    percentiles = np.percentile(final_vals, [5, 10, 25, 50, 75, 90, 95])

    return {
        "paths":          all_paths,
        "final_values":   final_vals,
        "total_returns":  total_returns,
        "initial_value":  initial_value,
        "n_days":         n_days,
        "n_simulations":  n_simulations,
        "percentiles": {
            "p5":  percentiles[0], "p10": percentiles[1], "p25": percentiles[2],
            "p50": percentiles[3], "p75": percentiles[4], "p90": percentiles[5],
            "p95": percentiles[6],
        },
        "expected_final":   final_vals.mean(),
        "prob_profit":      (final_vals > initial_value).mean(),
        "prob_loss_10pct":  (final_vals < initial_value * 0.90).mean(),
        "prob_loss_20pct":  (final_vals < initial_value * 0.80).mean(),
    }


# ── 3. VaR and CVaR ───────────────────────────────────────────────────────────

def compute_var_cvar(
    returns: pd.DataFrame,
    weights: dict,
    confidence_levels: list = [0.90, 0.95, 0.99],
    portfolio_value: float = 1_000_000,
) -> dict:
    """
    Three VaR methodologies at portfolio level:
      1. Historical Simulation (non-parametric — uses actual return distribution)
      2. Parametric (Gaussian — fast but assumes normality)
      3. Monte Carlo (forward-looking — uses simulated paths)

    CVaR (Conditional VaR / Expected Shortfall) for each level.
    """
    tickers = [t for t in weights if t in returns.columns]
    w = np.array([weights[t] for t in tickers])
    port_returns = returns[tickers] @ w

    results = {}
    for cl in confidence_levels:
        alpha = 1 - cl
        label = f"{cl:.0%}"

        # 1. Historical
        hist_var  = -np.percentile(port_returns, alpha * 100)
        hist_cvar = -port_returns[port_returns <= -hist_var].mean()

        # 2. Parametric (Gaussian)
        mu_port  = port_returns.mean()
        std_port = port_returns.std()
        para_var  = -(mu_port + stats.norm.ppf(alpha) * std_port)
        para_cvar = -(mu_port - std_port * stats.norm.pdf(stats.norm.ppf(alpha)) / alpha)

        # 3. Monte Carlo (simple)
        mc_returns = np.random.normal(mu_port, std_port, 50000)
        mc_var  = -np.percentile(mc_returns, alpha * 100)
        mc_cvar = -mc_returns[mc_returns <= -mc_var].mean()

        results[label] = {
            "confidence_level": cl,
            "alpha":            alpha,
            # Daily
            "hist_var_pct":     hist_var,
            "hist_cvar_pct":    hist_cvar,
            "para_var_pct":     para_var,
            "para_cvar_pct":    para_cvar,
            "mc_var_pct":       mc_var,
            "mc_cvar_pct":      mc_cvar,
            # Dollar amounts
            "hist_var_dollar":  hist_var  * portfolio_value,
            "hist_cvar_dollar": hist_cvar * portfolio_value,
            "para_var_dollar":  para_var  * portfolio_value,
            "para_cvar_dollar": para_cvar * portfolio_value,
            "mc_var_dollar":    mc_var    * portfolio_value,
            "mc_cvar_dollar":   mc_cvar   * portfolio_value,
        }

    return {
        "results": results,
        "portfolio_value": portfolio_value,
        "n_observations":  len(port_returns),
    }


# ── 4. Backtesting Framework ──────────────────────────────────────────────────

def backtest_momentum_strategy(
    prices: pd.DataFrame,
    lookback: int = 60,
    rebalance_freq: int = 20,
    top_n: int = 3,
    transaction_cost_bps: float = 10.0,  # 10 basis points per trade
    initial_capital: float = 1_000_000,
) -> dict:
    """
    Momentum strategy backtest:
    - Rank assets by lookback-period return every rebalance_freq days
    - Buy top_n assets equally weighted
    - Model transaction costs properly (bid-ask spread + slippage)
    - Compare against equal-weight benchmark

    Transaction cost modeling:
      cost = notional * (transaction_cost_bps / 10000)
      Applied on each asset that changes position
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    dates   = returns.index
    tickers = list(prices.columns)
    n       = len(tickers)

    portfolio_value = initial_capital
    bmark_value     = initial_capital
    current_weights = {t: 0.0 for t in tickers}
    port_history    = [initial_capital]
    bmark_history   = [initial_capital]
    trade_log       = []
    turnover_log    = []

    for i in range(lookback, len(dates)):
        date = dates[i]
        day_idx = i - lookback

        # Calculate equal-weight benchmark return
        eq_return = returns.loc[date].mean()
        bmark_value *= (1 + eq_return)

        # Momentum signal: lookback-period total return
        if day_idx % rebalance_freq == 0 and i >= lookback:
            lookback_returns = prices.iloc[i] / prices.iloc[i - lookback] - 1
            ranked = lookback_returns.sort_values(ascending=False)
            top_assets = ranked.head(top_n).index.tolist()

            new_weights = {t: (1.0 / top_n if t in top_assets else 0.0) for t in tickers}

            # Transaction costs: cost on assets that change weight
            turnover = sum(abs(new_weights[t] - current_weights.get(t, 0)) for t in tickers) / 2
            cost_pct = turnover * (transaction_cost_bps / 10_000)
            portfolio_value *= (1 - cost_pct)

            trade_log.append({
                "date":      str(date.date()),
                "positions": top_assets,
                "turnover":  round(turnover, 4),
                "cost_pct":  round(cost_pct * 100, 4),
            })
            turnover_log.append(turnover)
            current_weights = new_weights

        # Portfolio return based on current weights
        port_ret = sum(current_weights[t] * returns.loc[date, t] for t in tickers
                       if t in returns.columns)
        portfolio_value *= (1 + port_ret)
        port_history.append(portfolio_value)
        bmark_history.append(bmark_value)

    port_series  = pd.Series(port_history[-len(dates[lookback:]):], index=dates[lookback:])
    bmark_series = pd.Series(bmark_history[-len(dates[lookback:]):], index=dates[lookback:])

    port_daily_ret  = port_series.pct_change().dropna()
    bmark_daily_ret = bmark_series.pct_change().dropna()

    def sharpe(rets, rf=0.045/252):
        excess = rets - rf
        return excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0

    def max_drawdown(series):
        peak = series.expanding().max()
        dd   = (series - peak) / peak
        return dd.min()

    def cagr(series):
        n_years = len(series) / 252
        return (series.iloc[-1] / series.iloc[0]) ** (1 / n_years) - 1 if n_years > 0 else 0

    return {
        "portfolio_values":  port_series,
        "benchmark_values":  bmark_series,
        "portfolio_returns": port_daily_ret,
        "benchmark_returns": bmark_daily_ret,
        "trade_log":         pd.DataFrame(trade_log),
        "metrics": {
            "strategy": {
                "cagr":         cagr(port_series),
                "volatility":   port_daily_ret.std() * np.sqrt(252),
                "sharpe":       sharpe(port_daily_ret),
                "max_drawdown": max_drawdown(port_series),
                "total_return": (port_series.iloc[-1] - initial_capital) / initial_capital,
                "final_value":  port_series.iloc[-1],
            },
            "benchmark": {
                "cagr":         cagr(bmark_series),
                "volatility":   bmark_daily_ret.std() * np.sqrt(252),
                "sharpe":       sharpe(bmark_daily_ret),
                "max_drawdown": max_drawdown(bmark_series),
                "total_return": (bmark_series.iloc[-1] - initial_capital) / initial_capital,
                "final_value":  bmark_series.iloc[-1],
            },
        },
        "avg_turnover":      np.mean(turnover_log) if turnover_log else 0,
        "transaction_costs_bps": transaction_cost_bps,
    }


# ── 5. Correlation Regime Analysis ────────────────────────────────────────────

def correlation_regime_analysis(
    returns: pd.DataFrame,
    regime_labels: pd.Series,
) -> dict:
    """
    Compare asset correlations across market regimes.
    Shows how diversification breaks down in crisis periods —
    a critical risk insight for fintech portfolio managers.
    """
    calm_idx   = regime_labels[regime_labels == "Calm"].index
    crisis_idx = regime_labels[regime_labels == "Crisis"].index

    calm_returns   = returns.loc[returns.index.isin(calm_idx)]
    crisis_returns = returns.loc[returns.index.isin(crisis_idx)]

    corr_calm   = calm_returns.corr()
    corr_crisis = crisis_returns.corr()
    corr_delta  = corr_crisis - corr_calm  # How much correlation increased

    # Diversification benefit: avg pairwise correlation
    n = len(returns.columns)
    mask = np.triu(np.ones((n, n)), k=1).astype(bool)

    avg_corr_calm   = corr_calm.values[mask].mean()
    avg_corr_crisis = corr_crisis.values[mask].mean()

    return {
        "calm_corr":     corr_calm,
        "crisis_corr":   corr_crisis,
        "delta_corr":    corr_delta,
        "avg_calm":      avg_corr_calm,
        "avg_crisis":    avg_corr_crisis,
        "corr_increase": avg_corr_crisis - avg_corr_calm,
        "n_calm_days":   len(calm_returns),
        "n_crisis_days": len(crisis_returns),
    }


# ── 6. Factor Exposure ────────────────────────────────────────────────────────

def factor_exposure_analysis(returns: pd.DataFrame, weights: dict) -> dict:
    """
    Proxy factor exposure using asset return correlations as factor proxies.
    In production: use Fama-French or MSCI Barra factor data.
    Demonstrates: equity beta, rate sensitivity, USD sensitivity.
    """
    tickers = [t for t in weights if t in returns.columns]
    w = pd.Series(weights).reindex(tickers).fillna(0)

    port_returns = returns[tickers] @ w.values

    exposures = {}
    for ticker, asset_returns in returns.items():
        if len(asset_returns) < 10:
            continue
        beta, alpha, r2, p, _ = stats.linregress(asset_returns, port_returns)
        exposures[ticker] = {
            "beta_to_portfolio": round(beta, 3),
            "alpha":             round(alpha * 252, 4),
            "r_squared":         round(r2 ** 2, 3),
            "p_value":           round(p, 4),
            "weight":            weights.get(ticker, 0),
        }

    return {
        "exposures":   exposures,
        "port_returns": port_returns,
    }
