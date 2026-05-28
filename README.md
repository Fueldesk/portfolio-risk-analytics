# Portfolio Risk Analytics

**Quantitative finance risk platform — Modern Portfolio Theory, Monte Carlo, VaR/CVaR, Backtesting.**

Built by [Shelby Bearden](https://github.com/Fueldesk) | Shook Capital Analytics

---

## What This Is

A comprehensive multi-asset portfolio analytics system implementing core quantitative finance methodologies. Designed to demonstrate the kind of risk thinking that fintech companies, hedge funds, and financial institutions care about.

This is not tutorial finance. It implements the actual methods used by risk management teams — with proper correlation structure, transaction cost modeling, regime analysis, and multiple VaR methodologies compared side-by-side.

---

## The Analytical Stack

### 1. Markowitz Efficient Frontier (MPT)
Solves the mean-variance optimization problem using Sequential Quadratic Programming (scipy.optimize). Generates two optimal portfolios: Maximum Sharpe Ratio (best risk-adjusted return) and Minimum Variance (lowest possible risk). 5,000 random portfolios are simulated to visualize the full opportunity set.

**Why it matters:** Every institutional portfolio manager uses MPT as a baseline. The efficient frontier shows whether a portfolio is sub-optimal — and quantifies how much return is being left on the table for the risk taken.

### 2. Multi-Asset Monte Carlo Simulation
Cholesky decomposition generates properly correlated asset returns across 500 simulation paths × 252 trading days. Unlike single-asset MC, this accounts for the fact that equity drawdowns and bond rallies happen simultaneously — the correlation structure is what drives portfolio-level outcomes.

**Why it matters:** Single-asset MC overstates risk for diversified portfolios and understates it for concentrated ones. Correlation-aware MC is the only correct approach.

### 3. VaR and CVaR — Three Methodologies
Three parallel implementations for direct comparison:
- **Historical Simulation**: Non-parametric, uses actual distribution. Best for stable markets.
- **Parametric (Gaussian)**: Fast, analytically tractable, but underestimates fat tails.
- **Monte Carlo**: Forward-looking, flexible, industry standard for structured products.

CVaR (Expected Shortfall) is computed alongside VaR because it better captures tail risk — answering "given that the bad scenario occurs, how bad is it on average?" Basel III/IV requires CVaR reporting.

### 4. Historical Backtesting Framework
Momentum strategy: rank assets by 60-day return, hold top 3, rebalance every 20 days. Proper transaction cost modeling: turnover is calculated on every rebalance and cost (basis points) is applied to the notional change. Results compared against equal-weight benchmark.

**Why transaction costs matter:** Most amateur backtests ignore trading costs. For a strategy that rebalances monthly, 10 bps per trade compounds to meaningful drag over 5 years.

### 5. Correlation Regime Analysis
Splits history into Calm (85%) and Crisis (15%) regimes, computes correlation matrices for each, and shows the delta. The "diversification illusion" — where correlations surge to near-1 during crises — is the central risk insight of modern portfolio management.

**Why it matters:** A portfolio optimized on calm-market correlations will underperform its risk estimates during the periods when it matters most.

### 6. Factor Exposure Analysis
Computes asset-to-portfolio betas via OLS regression. Shows which assets drive portfolio returns (high R²) versus which provide idiosyncratic exposure. In production: augment with Fama-French or MSCI Barra factor data.

---

## Asset Universe

| Ticker | Asset | Sector | Ann. Return (approx) | Ann. Vol |
|--------|-------|--------|----------------------|----------|
| SPY | US Equities (S&P 500) | Equity | 10% | 16% |
| EFA | International Developed | Equity | 7% | 18% |
| EEM | Emerging Markets | Equity | 8% | 22% |
| QQQ | US Tech (Nasdaq) | Equity | 14% | 22% |
| TLT | Long-Term Treasuries | Fixed Income | 2% | 12% |
| HYG | High Yield Corporate | Fixed Income | 5% | 10% |
| GLD | Gold | Commodity | 4% | 14% |
| USO | Oil | Commodity | 3% | 32% |
| EUR | EUR/USD | FX | 0% | 8% |
| JPY | USD/JPY (inverse) | FX | 0% | 7% |

---

## Data Generation

Synthetic price history generated using:
- **Cholesky decomposition** for correlated return simulation
- **Student-t distribution** (df=5) for fat-tailed returns
- **Markov regime switching**: 85% Calm / 15% Crisis, with distinct correlation matrices per regime
- **Volatility scaling**: Crisis days have 2.5× higher volatility than calm days

---

## Analytical Decisions — Why Each One

| Decision | Rationale |
|----------|-----------|
| SQP for frontier optimization | Gradient-based optimizer handles the quadratic objective (minimize variance) with linear constraints (weights sum to 1). SLSQP is the scipy standard for constrained nonlinear problems. |
| Cholesky for MC correlation | Guaranteed positive semi-definite decomposition. Alternative (eigenvalue decomposition) introduces approximation error. |
| Student-t returns (df=5) | Empirical equity returns have kurtosis ~4-6 (fat tails). Gaussian assumption underestimates tail events by 20-40%. |
| Rolling 20-day rebalance | Monthly rebalance is the industry norm for systematic strategies. More frequent = higher turnover costs; less frequent = slower signal. |
| 10 bps transaction cost | Conservative estimate for liquid ETFs. Institutional desks typically 5-15 bps depending on size and liquidity. |
| CVaR alongside VaR | VaR tells you the threshold; CVaR tells you what's on the other side of it. Risk managers care about both. |

---

## Project Structure

```
portfolio-risk-analytics/
├── src/
│   ├── portfolio_data.py     # Synthetic multi-asset data generation
│   └── risk_models.py        # Core risk analytics (MPT, MC, VaR, backtest)
├── dashboard/
│   └── app.py                # Streamlit interactive dashboard
├── data/                     # Generated price history
└── README.md
```

---

## Running the Project

```bash
# Install dependencies
pip install pandas numpy scipy scikit-learn plotly streamlit matplotlib

# Generate data
python3 src/portfolio_data.py

# Launch dashboard
streamlit run dashboard/app.py
```

---

## Skills Demonstrated

- **Quantitative Finance**: MPT, Markowitz optimization, VaR/CVaR, factor exposure
- **Statistical Methods**: Cholesky decomposition, SQP optimization, linear regression, t-distributions
- **Risk Management**: Multi-methodology VaR comparison, regime analysis, correlation breakdown
- **Backtesting**: Transaction cost modeling, benchmark comparison, performance attribution
- **Python**: numpy, scipy.optimize, pandas, plotly, streamlit

---

*Built as part of the Shook Capital Data Analytics Portfolio — targeting fintech, financial services, and quantitative analytics roles.*
