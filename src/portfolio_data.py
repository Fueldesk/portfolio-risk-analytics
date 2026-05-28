"""
Portfolio Risk Analytics — Market Data Generator
=================================================
Generates synthetic multi-asset price data with:
  - Realistic return distributions (fat tails, skewness)
  - Correlation structure between assets
  - Volatility regime switching (calm vs. crisis periods)
  - Sector clustering of correlations

In production: replace with yfinance, Alpha Vantage, or Bloomberg data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ── Asset universe ─────────────────────────────────────────────────────────────
ASSETS = {
    # Equities
    "SPY":  {"name": "US Equities (S&P 500)",  "sector": "equity",   "mu": 0.10,  "sigma": 0.16},
    "EFA":  {"name": "Int'l Developed",         "sector": "equity",   "mu": 0.07,  "sigma": 0.18},
    "EEM":  {"name": "Emerging Markets",         "sector": "equity",   "mu": 0.08,  "sigma": 0.22},
    "QQQ":  {"name": "US Tech (Nasdaq)",         "sector": "equity",   "mu": 0.14,  "sigma": 0.22},
    # Fixed Income
    "TLT":  {"name": "Long-Term Treasuries",     "sector": "bonds",    "mu": 0.02,  "sigma": 0.12},
    "HYG":  {"name": "High Yield Corporate",     "sector": "bonds",    "mu": 0.05,  "sigma": 0.10},
    # Alternatives
    "GLD":  {"name": "Gold",                     "sector": "commodity","mu": 0.04,  "sigma": 0.14},
    "USO":  {"name": "Oil",                      "sector": "commodity","mu": 0.03,  "sigma": 0.32},
    # FX / Currency
    "EUR":  {"name": "EUR/USD",                  "sector": "fx",       "mu": 0.00,  "sigma": 0.08},
    "JPY":  {"name": "USD/JPY (inverse)",        "sector": "fx",       "mu": 0.00,  "sigma": 0.07},
}

# Correlation structure (base regime — calm market)
BASE_CORR = {
    #         SPY   EFA   EEM   QQQ   TLT   HYG   GLD   USO   EUR   JPY
    "SPY":  [ 1.00, 0.85, 0.75, 0.90, -0.30, 0.65, 0.10, 0.35, 0.20, -0.15],
    "EFA":  [ 0.85, 1.00, 0.80, 0.75, -0.25, 0.60, 0.15, 0.30, 0.35, -0.20],
    "EEM":  [ 0.75, 0.80, 1.00, 0.70, -0.20, 0.55, 0.20, 0.45, 0.40, -0.25],
    "QQQ":  [ 0.90, 0.75, 0.70, 1.00, -0.25, 0.60, 0.05, 0.30, 0.15, -0.10],
    "TLT":  [-0.30,-0.25,-0.20,-0.25,  1.00,-0.10, 0.40,-0.20, 0.05,  0.30],
    "HYG":  [ 0.65, 0.60, 0.55, 0.60, -0.10, 1.00, 0.05, 0.25, 0.20, -0.10],
    "GLD":  [ 0.10, 0.15, 0.20, 0.05,  0.40, 0.05, 1.00, 0.25, 0.35,  0.20],
    "USO":  [ 0.35, 0.30, 0.45, 0.30, -0.20, 0.25, 0.25, 1.00, 0.20, -0.15],
    "EUR":  [ 0.20, 0.35, 0.40, 0.15,  0.05, 0.20, 0.35, 0.20, 1.00, -0.45],
    "JPY":  [-0.15,-0.20,-0.25,-0.10,  0.30,-0.10, 0.20,-0.15,-0.45,  1.00],
}

# Crisis correlation (correlations rise sharply; diversification breaks down)
CRISIS_CORR = {
    #         SPY   EFA   EEM   QQQ   TLT   HYG   GLD   USO   EUR   JPY
    "SPY":  [ 1.00, 0.95, 0.90, 0.97, -0.55, 0.88, -0.20, 0.60, 0.40, -0.40],
    "EFA":  [ 0.95, 1.00, 0.92, 0.93, -0.50, 0.85, -0.15, 0.55, 0.50, -0.45],
    "EEM":  [ 0.90, 0.92, 1.00, 0.88, -0.45, 0.82, -0.10, 0.65, 0.55, -0.50],
    "QQQ":  [ 0.97, 0.93, 0.88, 1.00, -0.50, 0.85, -0.25, 0.58, 0.38, -0.38],
    "TLT":  [-0.55,-0.50,-0.45,-0.50,  1.00,-0.35, 0.60, -0.40, 0.10,  0.55],
    "HYG":  [ 0.88, 0.85, 0.82, 0.85, -0.35, 1.00, -0.15, 0.50, 0.35, -0.35],
    "GLD":  [-0.20,-0.15,-0.10,-0.25,  0.60,-0.15, 1.00, -0.10, 0.20,  0.45],
    "USO":  [ 0.60, 0.55, 0.65, 0.58, -0.40, 0.50, -0.10, 1.00, 0.30, -0.30],
    "EUR":  [ 0.40, 0.50, 0.55, 0.38,  0.10, 0.35, 0.20, 0.30, 1.00, -0.60],
    "JPY":  [-0.40,-0.45,-0.50,-0.38,  0.55,-0.35, 0.45,-0.30,-0.60,  1.00],
}


def _corr_dict_to_matrix(corr_dict: dict) -> np.ndarray:
    tickers = list(ASSETS.keys())
    n = len(tickers)
    mat = np.zeros((n, n))
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            mat[i, j] = corr_dict[t1][j]
    return mat


def generate_price_history(n_years: int = 5, freq: str = "D") -> pd.DataFrame:
    """
    Generate synthetic price history for all assets using Cholesky decomposition
    to produce properly correlated returns. Includes volatility regime switching.
    """
    tickers  = list(ASSETS.keys())
    n_assets = len(tickers)

    # Trading days
    end_date   = datetime.now()
    start_date = end_date - timedelta(days=int(n_years * 365))
    dates = pd.bdate_range(start=start_date, end=end_date)
    n_days = len(dates)

    # Per-asset annual parameters → daily
    mu_daily    = np.array([ASSETS[t]["mu"] / 252 for t in tickers])
    sigma_daily = np.array([ASSETS[t]["sigma"] / np.sqrt(252) for t in tickers])

    # Correlation matrices
    corr_calm   = _corr_dict_to_matrix(BASE_CORR)
    corr_crisis = _corr_dict_to_matrix(CRISIS_CORR)

    # Nearest positive-definite fix
    def nearest_pd(A):
        B = (A + A.T) / 2
        eigvals, eigvecs = np.linalg.eigh(B)
        eigvals = np.maximum(eigvals, 1e-6)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T

    corr_calm   = nearest_pd(corr_calm)
    corr_crisis = nearest_pd(corr_crisis)

    # Cholesky decompositions
    L_calm   = np.linalg.cholesky(corr_calm)
    L_crisis = np.linalg.cholesky(corr_crisis)

    # Simulate regimes: 15% of time in crisis
    regime = np.random.choice([0, 1], size=n_days, p=[0.85, 0.15])

    returns = np.zeros((n_days, n_assets))
    for i in range(n_days):
        z = np.random.standard_normal(n_assets)
        L = L_crisis if regime[i] == 1 else L_calm
        corr_z = L @ z

        # Fat tails via Student-t mixing (df=5)
        df = 5
        chi2 = np.random.chisquare(df) / df
        t_z = corr_z / np.sqrt(chi2)

        vol_mult = 2.5 if regime[i] == 1 else 1.0
        day_return = mu_daily + sigma_daily * t_z * vol_mult
        returns[i] = day_return

    # Compound returns to prices (start at 100)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + returns, axis=0),
        index=dates,
        columns=tickers,
    )
    prices.index.name = "date"

    # Store regime labels for later analysis
    regime_labels = pd.Series(
        ["Crisis" if r == 1 else "Calm" for r in regime],
        index=dates, name="regime"
    )

    return prices, regime_labels


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def save_data(prices: pd.DataFrame, returns: pd.DataFrame, regime: pd.Series, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    prices.to_csv(f"{out_dir}/prices.csv")
    returns.to_csv(f"{out_dir}/returns.csv")
    regime.to_csv(f"{out_dir}/regimes.csv")
    print(f"  Saved {len(prices)} days of data for {len(prices.columns)} assets")


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    print("Generating price history...")
    prices, regime = generate_price_history(n_years=5)
    returns = compute_returns(prices)
    save_data(prices, returns, regime, out_dir)
    print("Done.")
