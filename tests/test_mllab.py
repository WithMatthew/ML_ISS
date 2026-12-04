"""Unit tests for the lightweight mllab data helper."""

from __future__ import annotations

import numpy as np

from mllab.data import generate_simple_market, make_volatility_dataset


def test_generate_simple_market_deterministic():
    p1 = generate_simple_market(n_days=200, seed=1)
    p2 = generate_simple_market(n_days=200, seed=1)
    assert p1.equals(p2)
    assert (p1.values > 0).all()


def test_make_volatility_dataset_shape_and_correlation():
    df = make_volatility_dataset(ticker="SPY", past_window=20, future_window=5, source="synthetic", verbose=False)
    assert list(df.columns) == ["daily_return", "past_vol", "future_vol"]
    assert not df.isna().any().any()
    # Volatility clustering means past_vol and future_vol have strong positive correlation
    corr = float(np.corrcoef(df["past_vol"].values, df["future_vol"].values)[0, 1])
    assert corr > 0.35
