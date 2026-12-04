"""Minimal, transparent market data helper for ML Lab.

Only uses concepts every beginner already knows:
- Daily close prices
- Daily percentage returns: (P_t / P_{t-1}) - 1
- Rolling annualized volatility: std(returns) * sqrt(252)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

CORE_ETFS: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD")


def generate_simple_market(
    tickers: Iterable[str] = CORE_ETFS,
    n_days: int = 1500,
    start: str = "2018-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a clean synthetic price series with realistic volatility clustering.

    Used automatically as a deterministic fallback if offline or in unit tests.
    """
    rng = np.random.default_rng(seed)
    names = list(tickers)
    dates = pd.bdate_range(start=start, periods=n_days)

    data = {}
    for idx, sym in enumerate(names):
        # Smooth AR(1) log-volatility process -> realistic volatility clustering (corr ~ 0.6)
        log_vol = np.zeros(n_days)
        rets = np.zeros(n_days)
        base_log_vol = np.log(0.008 + 0.002 * (idx % 3))
        log_vol[0] = base_log_vol
        for t in range(1, n_days):
            log_vol[t] = (
                0.975 * log_vol[t - 1]
                + 0.025 * base_log_vol
                + rng.normal(0.0, 0.11)
            )
            daily_vol = float(np.exp(np.clip(log_vol[t], np.log(0.003), np.log(0.08))))
            rets[t] = 0.0003 + rng.normal(0.0, daily_vol)
        data[sym] = 100.0 * np.cumprod(1.0 + np.clip(rets, -0.2, 0.2))

    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


def _cache_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "cache"


def load_prices(
    tickers: Iterable[str] = CORE_ETFS,
    start: str = "2016-01-01",
    source: str = "auto",
    verbose: bool = True,
) -> pd.DataFrame:
    """Load daily adjusted close prices for a few familiar ETFs (SPY, QQQ, TLT, GLD).

    - source="auto": reads local cache if available, else downloads via yfinance,
      and falls back to synthetic data if offline.
    - source="synthetic": always returns deterministic synthetic prices.
    """
    names = list(tickers)
    if source == "synthetic":
        return generate_simple_market(tickers=names, start=start)

    cdir = _cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    # Reuse any existing parquet cache that contains all requested tickers
    for parquet_file in sorted(cdir.glob("*.parquet")):
        try:
            cached = pd.read_parquet(parquet_file)
            if set(names).issubset(set(cached.columns)):
                out = cached.loc[cached.index >= start, names].dropna()
                if len(out) >= 100:
                    if verbose:
                        print(
                            f"[mllab] Loaded {names} from cache "
                            f"({out.index.min().date()} -> {out.index.max().date()}, {len(out)} days)"
                        )
                    return out
        except Exception:
            continue

    # Download via yfinance if not cached
    try:
        import yfinance as yf

        if verbose:
            print(f"[mllab] Downloading {names} via yfinance...")
        raw = yf.download(tickers=names, start=start, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            raise RuntimeError("Empty download from yfinance")
        prices = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": names[0]})
        prices = prices.reindex(columns=names).ffill().dropna()
        prices.index.name = "Date"
        prices.to_parquet(cdir / f"etf_core_{start}.parquet")
        if verbose:
            print(
                f"[mllab] Downloaded & cached {names} "
                f"({prices.index.min().date()} -> {prices.index.max().date()}, {len(prices)} days)"
            )
        return prices
    except Exception as exc:
        if verbose:
            print(f"[mllab] Offline fallback ({exc}) -> using synthetic market data.")
        return generate_simple_market(tickers=names, start=start)


def make_volatility_dataset(
    ticker: str = "SPY",
    past_window: int = 20,
    future_window: int = 5,
    source: str = "auto",
    verbose: bool = True,
) -> pd.DataFrame:
    """Build a beginner-friendly (X, y) dataset from a single ETF's returns & volatility.

    Columns returned:
    - `daily_return`: daily percentage return of the ETF
    - `past_vol`:     annualized volatility over the past `past_window` days (Feature X)
    - `future_vol`:   annualized volatility over the next `future_window` days (Target y)
    """
    prices = load_prices(tickers=(ticker,), source=source, verbose=verbose)[ticker]
    ret = prices.pct_change()
    past_vol = ret.rolling(past_window).std() * np.sqrt(252)
    # Future volatility over days (t+1 ... t+future_window)
    future_vol = ret.rolling(future_window).std().shift(-future_window) * np.sqrt(252)

    df = pd.DataFrame(
        {
            "daily_return": ret,
            "past_vol": past_vol,
            "future_vol": future_vol,
        }
    ).dropna()
    return df
